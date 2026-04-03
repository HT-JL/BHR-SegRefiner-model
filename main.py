import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from dataset.segmentation_dataset import SegmentationDataset, get_transforms
from models.variant_unet import ResUNetWithUNetPlusPlus_SegRefiner
from models.seg_refiner import SegRefiner
from training.losses import SegRefinerLoss
from training.train_val import train_one_epoch, validate, evaluate_noise_filter_effect, compare_with_and_without_filter


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | GPU Mem: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB")

    train_img_dir = "your path to train images"
    train_coarse_dir = "your path to coarse masks"
    train_true_dir = "your path to true masks"

    val_img_dir = "your path to val images"
    val_coarse_dir = "your path to coarse masks"
    val_true_dir = "your path to true masks"

    save_dir = "result_improved"
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_model.pth")

    epochs = 50
    batch_size = 1
    accumulate_steps = 1
    init_lr = 1e-4
    weight_decay = 1e-4
    warmup_epochs = 5

    noise_filter_config = {
        'enabled': True,
        'min_connected_area': 30,
        'connectivity_radius': 5,
        'train_apply': False,
        'val_apply': False,
        'post_process_only': True
    }

    train_transform = get_transforms(is_train=True)
    val_transform = get_transforms(is_train=False)

    train_dataset = SegmentationDataset(
        image_dir=train_img_dir,
        coarse_mask_dir=train_coarse_dir,
        true_mask_dir=train_true_dir,
        transform=train_transform
    )
    val_dataset = SegmentationDataset(
        image_dir=val_img_dir,
        coarse_mask_dir=val_coarse_dir,
        true_mask_dir=val_true_dir,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True
    )
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    base_unet = ResUNetWithUNetPlusPlus_SegRefiner(
        input_size=(4, 256, 256),
        num_classes=2,
        dropout=0.1
    )

    model = SegRefiner(
        base_unet=base_unet,
        timesteps=16,
        enable_noise_filter=noise_filter_config['enabled'],
        noise_filter_params={
            'min_connected_area': noise_filter_config['min_connected_area'],
            'connectivity_radius': noise_filter_config['connectivity_radius']
        }
    ).to(device)

    if noise_filter_config['enabled']:
        print("\n" + "=" * 50)
        print("")
        print(f"   {noise_filter_config['min_connected_area']} ")
        print(f"  {noise_filter_config['connectivity_radius']} ")
        print(f"   {'yes' if noise_filter_config['train_apply'] else 'no'}")
        print(f"  {'yes' if noise_filter_config['val_apply'] else 'no'}")
        print(f"  {'yes' if noise_filter_config['post_process_only'] else 'no'}")
        print("=" * 50 + "\n")
    else:
        print("\n[Info] \n")

    criterion = SegRefinerLoss(alpha=0.2, beta=0.4, gamma=0.4)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=init_lr, weight_decay=weight_decay
    )

    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
    )

    best_val_iou = 0.0

    training_history = {
        'epoch': [],
        'train_loss': [], 'train_iou': [], 'train_mba': [], 'train_mpa': [], 'train_dice': [],
        'val_loss': [], 'val_iou': [], 'val_mba': [], 'val_mpa': [], 'val_dice': []
    }

    for epoch in range(1, epochs + 1):
        print(f"\n= Epoch {epoch}/{epochs} =")
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Current LR: {current_lr:.6f}")

        train_loss, train_iou, train_mba, train_mpa, train_dice = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            accumulate_steps=accumulate_steps
        )

        val_loss, val_iou, val_mba, val_mpa, val_dice = validate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            vis_interval=5
        )

        scheduler.step()

        training_history['epoch'].append(epoch)
        training_history['train_loss'].append(train_loss)
        training_history['train_iou'].append(train_iou)
        training_history['train_mba'].append(train_mba)
        training_history['train_mpa'].append(train_mpa)
        training_history['train_dice'].append(train_dice)
        training_history['val_loss'].append(val_loss)
        training_history['val_iou'].append(val_iou)
        training_history['val_mba'].append(val_mba)
        training_history['val_mpa'].append(val_mpa)
        training_history['val_dice'].append(val_dice)

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), best_model_path)
            print(f"[Info] Best model saved! Best Val IOU: {best_val_iou:.4f}")

        if epoch % 10 == 0 and noise_filter_config['enabled']:
            print("\n" + "=" * 40)
            print(f"Epoch {epoch} - :")
            original_iou, filtered_iou, improvement = evaluate_noise_filter_effect(
                model, val_loader, device,
                min_area=noise_filter_config['min_connected_area']
            )
            print("=" * 40)

    print(f"\n" + "=" * 60)
    print("Training finished!")
    print(f"Best Val IOU: {best_val_iou:.4f}")
    print(f"Best model path: {best_model_path}")
    print("=" * 60)

    if noise_filter_config['enabled']:
        print("\n:")
        model.load_state_dict(torch.load(best_model_path))

        original_iou, filtered_iou, improvement = evaluate_noise_filter_effect(
            model, val_loader, device,
            min_area=noise_filter_config['min_connected_area']
        )

        if improvement is not None:
            print(f"\n:")
            print(f": {original_iou:.4f}")
            print(f": {filtered_iou:.4f}")
            print(f": {improvement:.4f}")
            print(f": {improvement / original_iou * 100:.2f}%")

        print(f"\n...")
        compare_with_and_without_filter(
            model, val_loader, device,
            num_samples=3,
            min_area=noise_filter_config['min_connected_area']
        )

    history_path = os.path.join(save_dir, "training_history.pth")
    torch.save(training_history, history_path)
    print(f"\n: {history_path}")


def test_single_image_with_noise_filter(model_path, image_path, coarse_mask_path, device, min_area=30):
    base_unet = ResUNetWithUNetPlusPlus_SegRefiner(
        input_size=(4, 256, 256),
        num_classes=2,
        dropout=0.1
    )
    model = SegRefiner(
        base_unet=base_unet,
        timesteps=16,
        enable_noise_filter=True
    ).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    from PIL import Image
    import torchvision.transforms as transforms

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = transform(Image.open(image_path).convert('RGB')).unsqueeze(0).to(device)
    coarse_mask = transform(Image.open(coarse_mask_path).convert('L')).unsqueeze(0).to(device)

    with torch.no_grad():
        input_4ch = torch.cat([image, coarse_mask], dim=1)

        pred_logits, confidence = model.forward_with_aux(input_4ch, coarse_mask)

        from training.train_val import apply_simple_noise_filter
        filtered_pred_logits = apply_simple_noise_filter(pred_logits, min_area)

        final_mask = torch.sigmoid(filtered_pred_logits[:, 0:1])
        pred_mask = (final_mask > 0.5).float()

        from training.train_val import visualize_pred
        visualize_pred(
            image[0], coarse_mask[0], pred_mask[0],
            torch.cat([final_mask[0], confidence[0].unsqueeze(0)], dim=0),
            epoch=0
        )

    return pred_mask.cpu().squeeze().numpy()


if __name__ == "__main__":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.backends.cudnn.benchmark = True

    if len(sys.argv) > 1 and sys.argv[1] == "test_single":
        if len(sys.argv) == 5:
            model_path = sys.argv[2]
            image_path = sys.argv[3]
            coarse_mask_path = sys.argv[4]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            test_single_image_with_noise_filter(model_path, image_path, coarse_mask_path, device)
        else:
            print(": python main.py test_single <model_path> <image_path> <coarse_mask_path>")
    else:
        main()