import os
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SegmentationDataset(Dataset):
    def __init__(self,
                 image_dir,
                 coarse_mask_dir,
                 true_mask_dir,
                 transform=None,
                 # 掩码命名规则（适配用户多格式）
                 true_mask_prefixes=["Mask-", "binary_", ""],
                 true_mask_suffixes=[".tif", ".png"],
                 coarse_mask_prefixes=[""],
                 coarse_mask_suffixes=[".png", ".tif"],
                 # 修改参数
                 target_size=256,  # 保持256×256以减少内存
                 smooth_masks=True):  # 是否平滑掩码
        self.image_dir = image_dir
        self.coarse_mask_dir = coarse_mask_dir
        self.true_mask_dir = true_mask_dir
        self.transform = transform
        self.target_size = target_size
        self.smooth_masks = smooth_masks

        # 掩码规则配置
        self.true_mask_prefixes = true_mask_prefixes
        self.true_mask_suffixes = true_mask_suffixes
        self.coarse_mask_prefixes = coarse_mask_prefixes
        self.coarse_mask_suffixes = coarse_mask_suffixes

        # 筛选有效图像
        valid_ext = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
        self.image_filenames = [
            f for f in sorted(os.listdir(image_dir))
            if f.lower().endswith(valid_ext)
        ]
        assert len(self.image_filenames) > 0, f"图像目录 {image_dir} 无有效文件"

    def __len__(self):
        return len(self.image_filenames)

    def _smooth_mask_edges(self, mask):
        """平滑掩码边缘，消除锯齿和像素化效果"""
        mask_uint8 = (mask * 255).astype(np.uint8)

        # 使用形态学操作平滑边缘
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # 减小核大小

        # 先闭运算填补小空洞，再开运算去除小噪声
        smoothed = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
        smoothed = cv2.morphologyEx(smoothed, cv2.MORPH_OPEN, kernel)

        # 轻微高斯模糊平滑锯齿（减小模糊程度）
        smoothed = cv2.GaussianBlur(smoothed, (3, 3), 0.3)

        # 重新二值化保持清晰度
        _, smoothed = cv2.threshold(smoothed, 128, 255, cv2.THRESH_BINARY)

        return (smoothed / 255.0).astype(np.float32)

    # 粗掩码优化：改进版本
    def _optimize_coarse_mask(self, coarse_mask):
        """输入：(H,W) 0-1 float；输出：优化后的0-1 float"""
        coarse_uint8 = (coarse_mask * 255).astype(np.uint8)

        # 改进的形态学操作（减小核大小节省内存）
        # 1. 先去除小噪声
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        denoised = cv2.morphologyEx(coarse_uint8, cv2.MORPH_OPEN, kernel_open)

        # 2. 填补小空洞
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        filled = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel_close)

        # 3. 平滑边缘
        if self.smooth_masks:
            filled = self._smooth_mask_edges(filled / 255.0) * 255

        return (filled / 255.0).astype(np.float32)

    # 动态查找掩码路径
    def _find_mask_path(self, img_name, mask_dir, prefixes, suffixes):
        tried = []
        for p in prefixes:
            for s in suffixes:
                fname = f"{p}{img_name}{s}"
                path = os.path.join(mask_dir, fname)
                tried.append(path)
                if os.path.exists(path):
                    return path, fname
        raise OSError(f"未找到掩码！图像名：{img_name}\n尝试路径：\n" + "\n".join(tried))

    def __getitem__(self, idx):
        # 解析图像名
        img_with_ext = self.image_filenames[idx]
        img_name = os.path.splitext(img_with_ext)[0]

        # 1. 加载图像
        img_path = os.path.join(self.image_dir, img_with_ext)

        # 使用PIL加载并立即调整大小以减少内存占用
        with Image.open(img_path) as img:
            img_resized = img.convert("RGB").resize(
                (self.target_size, self.target_size),
                Image.BICUBIC  # 使用双三次插值
            )
            image = np.array(img_resized, dtype=np.uint8)

        # 2. 加载并优化粗掩码
        coarse_path, _ = self._find_mask_path(
            img_name, self.coarse_mask_dir, self.coarse_mask_prefixes, self.coarse_mask_suffixes
        )
        with Image.open(coarse_path) as mask:
            mask_resized = mask.convert("L").resize(
                (self.target_size, self.target_size),
                Image.NEAREST  # 掩码使用最近邻插值
            )
            coarse_mask = np.array(mask_resized, dtype=np.float32) / 255.0

        coarse_mask = self._optimize_coarse_mask(coarse_mask)

        # 3. 加载真实掩码
        true_path, _ = self._find_mask_path(
            img_name, self.true_mask_dir, self.true_mask_prefixes, self.true_mask_suffixes
        )
        with Image.open(true_path) as mask:
            mask_resized = mask.convert("L").resize(
                (self.target_size, self.target_size),
                Image.NEAREST  # 掩码使用最近邻插值
            )
            true_mask = np.array(mask_resized, dtype=np.float32) / 255.0

        true_mask = (true_mask > 0.5).astype(np.float32)  # 二值化

        # 对真实掩码也进行平滑处理
        if self.smooth_masks:
            true_mask = self._smooth_mask_edges(true_mask)

        # 4. 数据增强
        if self.transform:
            augmented = self.transform(
                image=image,  # 输入：(H,W,C)
                mask1=coarse_mask,  # 输入：(H,W)
                mask2=true_mask  # 输入：(H,W)
            )

            # 处理图像维度
            image = augmented["image"]
            if len(image.shape) == 3 and image.shape[0] != 3:
                image = image.permute(2, 0, 1)

            # 处理粗掩码
            coarse_mask = augmented["mask1"]
            if len(coarse_mask.shape) == 2:
                coarse_mask = coarse_mask.unsqueeze(0)

            # 处理真实掩码
            true_mask = augmented["mask2"]
            if len(true_mask.shape) == 2:
                true_mask = true_mask.unsqueeze(0)
        else:
            # 未使用增强时，手动转为Tensor
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            coarse_mask = torch.from_numpy(coarse_mask).unsqueeze(0).float()
            true_mask = torch.from_numpy(true_mask).unsqueeze(0).float()

        return {
            "image": image,  # (3, H, W)
            "coarse_mask": coarse_mask,  # (1, H, W)
            "true_mask": true_mask  # (1, H, W)
        }


def get_transforms(is_train=True, target_size=256):
    """改进的数据增强变换 - 内存友好版本

    主要改进：
    1. 保持256×256分辨率减少内存占用
    2. 图像使用双三次插值提高质量
    3. 掩码使用最近邻插值保持锐利边缘
    4. 减少内存密集型的增强操作
    """
    # 图像使用双三次插值，掩码使用最近邻插值
    image_interpolation = cv2.INTER_CUBIC  # 双三次插值
    mask_interpolation = cv2.INTER_NEAREST

    if is_train:
        return A.Compose([
            # 确保尺寸统一（虽然已经预处理，但作为保险）
            A.Resize(
                height=target_size,
                width=target_size,
                interpolation=image_interpolation
            ),

            # 轻量级空间增强（节省内存）
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),

            # 移除内存密集的弹性形变
            # 使用轻量级几何变换替代
            A.ShiftScaleRotate(
                p=0.3,
                shift_limit=0.05,  # 轻微平移
                scale_limit=0.05,  # 轻微缩放
                rotate_limit=10,  # 轻微旋转
                interpolation=image_interpolation,
                mask_interpolation=mask_interpolation
            ),

            # 颜色增强（轻量）
            A.RandomBrightnessContrast(
                p=0.3,
                brightness_limit=(-0.1, 0.1),
                contrast_limit=(-0.1, 0.1)
            ),
            # 移除高斯噪声以减少计算

            # 标准化和Tensor转换
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], additional_targets={
            "mask1": "mask",
            "mask2": "mask"
        })
    else:
        return A.Compose([
            # 验证集只进行resize和标准化
            A.Resize(
                height=target_size,
                width=target_size,
                interpolation=image_interpolation
            ),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], additional_targets={
            "mask1": "mask",
            "mask2": "mask"
        })


def postprocess_predicted_mask(pred_mask, threshold=0.5, smooth=True):
    """后处理预测的掩码，改善视觉效果 - 内存友好版本

    Args:
        pred_mask: 模型输出的概率图 (1, H, W) 或 (H, W)
        threshold: 二值化阈值
        smooth: 是否进行平滑处理

    Returns:
        处理后的二值掩码
    """
    # 确保是numpy数组
    if torch.is_tensor(pred_mask):
        mask_np = pred_mask.squeeze().cpu().numpy()
    else:
        mask_np = pred_mask.squeeze()

    # 二值化
    binary_mask = (mask_np > threshold).astype(np.uint8) * 255

    if smooth:
        # 轻量级形态学操作平滑边缘（减小核大小）
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        # 单次闭运算同时填补空洞和去除噪声
        smoothed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

        # 轻微高斯模糊平滑锯齿
        smoothed = cv2.GaussianBlur(smoothed, (3, 3), 0.3)

        # 重新二值化保持清晰度
        _, final_mask = cv2.threshold(smoothed, 128, 255, cv2.THRESH_BINARY)
    else:
        final_mask = binary_mask

    return final_mask / 255.0  # 返回0-1范围的掩码


def optimize_memory_usage():
    """优化内存使用的工具函数"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()


# 内存友好的数据加载器配置
def get_memory_friendly_dataloader(dataset, batch_size=4, num_workers=2, pin_memory=True):
    """获取内存友好的数据加载器配置"""
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )


# 可视化工具函数（内存优化版）
def visualize_masks_comparison(original, coarse, true, predicted, save_path=None):
    """可视化比较原始图像和各种掩码 - 内存优化版本"""
    import matplotlib.pyplot as plt

    # 立即显示，不保存过多中间数据
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # 原始图像
    if torch.is_tensor(original):
        img_display = original.permute(1, 2, 0).cpu().numpy()
        # 反标准化用于显示
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_display = img_display * std + mean
        img_display = np.clip(img_display, 0, 1)
    else:
        img_display = original

    axes[0, 0].imshow(img_display)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')

    # 优化后的粗掩码
    if torch.is_tensor(coarse):
        coarse_display = coarse.squeeze().cpu().numpy()
    else:
        coarse_display = coarse.squeeze()
    axes[0, 1].imshow(coarse_display, cmap='gray')
    axes[0, 1].set_title("Optimized Coarse Mask")
    axes[0, 1].axis('off')

    # 真实掩码
    if torch.is_tensor(true):
        true_display = true.squeeze().cpu().numpy()
    else:
        true_display = true.squeeze()
    axes[1, 0].imshow(true_display, cmap='gray')
    axes[1, 0].set_title("True Mask")
    axes[1, 0].axis('off')

    # 预测掩码（处理后）
    pred_processed = postprocess_predicted_mask(predicted)
    axes[1, 1].imshow(pred_processed, cmap='gray')
    axes[1, 1].set_title("Processed Predicted Mask")
    axes[1, 1].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')  # 降低DPI节省内存
    plt.show()
    plt.close(fig)  # 立即关闭图形释放内存


# 使用示例
if __name__ == "__main__":
    # 创建内存友好的数据集实例
    dataset = SegmentationDataset(
        image_dir="path/to/images",
        coarse_mask_dir="path/to/coarse_masks",
        true_mask_dir="path/to/true_masks",
        transform=get_transforms(is_train=True, target_size=256),
        target_size=256,
        smooth_masks=True
    )

    # 测试一个样本
    sample = dataset[0]
    print(f"图像形状: {sample['image'].shape}")
    print(f"粗掩码形状: {sample['coarse_mask'].shape}")
    print(f"真实掩码形状: {sample['true_mask'].shape}")