import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime
from scipy import ndimage

train_history = {
    'loss': [], 'iou': [], 'mba': [], 'mpa': [], 'dice': [],
    'val_loss': [], 'val_iou': [], 'val_mba': [], 'val_mpa': [], 'val_dice': []
}


def save_metrics_to_txt(epoch, train_metrics, val_metrics, filename="training_metrics.txt"):
    train_loss, train_iou, train_mba, train_mpa, train_dice = train_metrics
    val_loss, val_iou, val_mba, val_mpa, val_dice = val_metrics

    if not os.path.exists(filename):
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
            f.write("Epoch\tTrain_Loss\tTrain_IOU\tTrain_mBA\tTrain_MPA\tTrain_Dice\t"
                    "Val_Loss\tVal_IOU\tVal_mBA\tVal_MPA\tVal_Dice\n")

    with open(filename, 'a', encoding='utf-8') as f:
        f.write(f"{epoch}\t{train_loss:.6f}\t{train_iou:.6f}\t{train_mba:.6f}\t{train_mpa:.6f}\t{train_dice:.6f}\t"
                f"{val_loss:.6f}\t{val_iou:.6f}\t{val_mba:.6f}\t{val_mpa:.6f}\t{val_dice:.6f}\n")


def plot_metrics(history, save_path="training_metrics.png"):
    epochs = range(1, len(history['loss']) + 1)

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 600
    plt.rcParams['savefig.dpi'] = 600

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(fontsize=16, fontweight='bold')

    axes[0, 0].plot(epochs, history['iou'], 'b-', linewidth=2, label='Train_IOU', alpha=0.8)
    axes[0, 0].plot(epochs, history['val_iou'], 'r-', linewidth=2, label='Val_IOU', alpha=0.8)
    axes[0, 0].set_title('IOU', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('IOU')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, history['mba'], 'b-', linewidth=2, label='Train_mBA', alpha=0.8)
    axes[0, 1].plot(epochs, history['val_mba'], 'r-', linewidth=2, label='Val_mBA', alpha=0.8)
    axes[0, 1].set_title('mBA', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('mBA')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, history['mpa'], 'b-', linewidth=2, label='Train_MPA', alpha=0.8)
    axes[1, 0].plot(epochs, history['val_mpa'], 'r-', linewidth=2, label='Val_MPA', alpha=0.8)
    axes[1, 0].set_title('MPA', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MPA')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, history['dice'], 'b-', linewidth=2, label='Train_Dice', alpha=0.8)
    axes[1, 1].plot(epochs, history['val_dice'], 'r-', linewidth=2, label='Val_Dice', alpha=0.8)
    axes[1, 1].set_title('Dice', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Dice')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['loss'], 'b-', linewidth=2, label='Train_Loss', alpha=0.8)
    plt.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Val_Loss', alpha=0.8)
    plt.title(fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('loss_curve.png', bbox_inches='tight', dpi=300)
    plt.show()


def calculate_iou(pred_logits, true_mask, threshold=0.5):
    pred_mask = (torch.sigmoid(pred_logits[:, 0:1, :, :]) > threshold).float()
    true_mask = true_mask.float()

    intersection = (pred_mask * true_mask).sum(dim=(1, 2, 3))
    union = pred_mask.sum(dim=(1, 2, 3)) + true_mask.sum(dim=(1, 2, 3)) - intersection
    iou = torch.where(union == 0, torch.tensor(1.0, device=pred_logits.device), intersection / (union + 1e-6))
    return iou.mean()


def calculate_mba(pred_logits, true_mask, threshold=0.5):
    pred_mask = (torch.sigmoid(pred_logits[:, 0:1, :, :]) > threshold).float()
    true_mask = true_mask.float()

    tp = (pred_mask * true_mask).sum()
    tn = ((1 - pred_mask) * (1 - true_mask)).sum()
    total = pred_mask.numel()
    return (tp + tn) / total


def calculate_mpa(pred_logits, true_mask, threshold=0.5):
    pred_mask = (torch.sigmoid(pred_logits[:, 0:1, :, :]) > threshold).float()
    true_mask = true_mask.float()

    classes = [0, 1]

    pa_per_class = []
    for class_id in classes:
        if class_id == 1:
            tp = ((pred_mask == 1) & (true_mask == 1)).float().sum()
            fn = ((pred_mask == 0) & (true_mask == 1)).float().sum()
            denominator = tp + fn
            pa = tp / (denominator + 1e-6)
        else:
            tn = ((pred_mask == 0) & (true_mask == 0)).float().sum()
            fp = ((pred_mask == 1) & (true_mask == 0)).float().sum()
            denominator = tn + fp
            pa = tn / (denominator + 1e-6)

        pa_per_class.append(pa)

    mpa = torch.stack(pa_per_class).mean()
    return mpa


def calculate_dice(pred_logits, true_mask, threshold=0.5):
    pred_mask = (torch.sigmoid(pred_logits[:, 0:1, :, :]) > threshold).float()
    true_mask = true_mask.float()

    intersection = (pred_mask * true_mask).sum(dim=(1, 2, 3))
    pred_area = pred_mask.sum(dim=(1, 2, 3))
    true_area = true_mask.sum(dim=(1, 2, 3))

    dice = (2.0 * intersection) / (pred_area + true_area + 1e-6)

    dice = torch.where((pred_area == 0) & (true_area == 0),
                       torch.tensor(1.0, device=pred_logits.device), dice)

    return dice.mean()


def apply_simple_noise_filter(pred_logits, min_area=30):
    batch_size = pred_logits.shape[0]
    filtered_masks = []

    for i in range(batch_size):
        mask_logits = pred_logits[i:i + 1, 0:1]  # [1, 1, H, W]
        pred_mask = torch.sigmoid(mask_logits)

        mask_np = pred_mask.squeeze().cpu().numpy()  # [H, W]
        binary_mask = (mask_np > 0.5).astype(np.float32)

        labeled_mask, num_features = ndimage.label(binary_mask)
        cleaned_mask = np.zeros_like(binary_mask)

        for label in range(1, num_features + 1):
            component_mask = (labeled_mask == label)
            area = np.sum(component_mask)
            if area >= min_area:
                cleaned_mask[component_mask] = 1.0

        cleaned_tensor = torch.from_numpy(cleaned_mask).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        filtered_masks.append(cleaned_tensor)

    filtered_tensor = torch.cat(filtered_masks, dim=0).to(pred_logits.device)

    final_output = torch.cat([
        torch.logit(filtered_tensor.clamp(1e-6, 1 - 1e-6)),
    ], dim=1)

    return final_output


def train_one_epoch(model, train_loader, optimizer, criterion, device, accumulate_steps=2):
    model.train()
    total_loss = 0.0
    total_iou = 0.0
    total_mba = 0.0
    total_mpa = 0.0
    total_dice = 0.0
    num_batches = len(train_loader)

    optimizer.zero_grad()
    pbar = tqdm(train_loader, desc="Training")

    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device)
        coarse_masks = batch["coarse_mask"].to(device)
        true_masks = batch["true_mask"].to(device)

        assert images.shape[1] == 3, f"{images.shape[1]}（3）"
        assert coarse_masks.shape[1] == 1, f"{coarse_masks.shape[1]}（1）"

        input_4ch = torch.cat([images, coarse_masks], dim=1)

        pred_logits, _ = model.forward_with_aux(input_4ch, coarse_masks)
        loss, bce_loss, dice_loss = criterion(pred_logits, true_masks)

        loss = loss / accumulate_steps
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        if (batch_idx + 1) % accumulate_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        batch_iou = calculate_iou(pred_logits, true_masks)
        batch_mba = calculate_mba(pred_logits, true_masks)
        batch_mpa = calculate_mpa(pred_logits, true_masks)
        batch_dice = calculate_dice(pred_logits, true_masks)

        total_loss += loss.item() * accumulate_steps
        total_iou += batch_iou.item()
        total_mba += batch_mba.item()
        total_mpa += batch_mpa.item()
        total_dice += batch_dice.item()

        pbar.set_postfix({
            "loss": f"{total_loss / (batch_idx + 1):.4f}",
            "iou": f"{total_iou / (batch_idx + 1):.4f}",
            "mba": f"{total_mba / (batch_idx + 1):.4f}",
            "mpa": f"{total_mpa / (batch_idx + 1):.4f}",
            "dice": f"{total_dice / (batch_idx + 1):.4f}"
        })

        del images, coarse_masks, true_masks, input_4ch, pred_logits, loss
        torch.cuda.empty_cache()

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    avg_mba = total_mba / num_batches
    avg_mpa = total_mpa / num_batches
    avg_dice = total_dice / num_batches
    print(
        f"[Train] Loss: {avg_loss:.4f} | IOU: {avg_iou:.4f} | mBA: {avg_mba:.4f} | MPA: {avg_mpa:.4f} | Dice: {avg_dice:.4f}")
    return avg_loss, avg_iou, avg_mba, avg_mpa, avg_dice


def validate(model, val_loader, criterion, device, epoch, vis_interval=5):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_mba = 0.0
    total_mpa = 0.0
    total_dice = 0.0
    num_batches = len(val_loader)

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating")
        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(device)
            coarse_masks = batch["coarse_mask"].to(device)
            true_masks = batch["true_mask"].to(device)
            assert len(images.shape) == 4, f"{len(images.shape)}（4）"
            assert len(coarse_masks.shape) == 4, f"{len(coarse_masks.shape)}（4）"

            input_4ch = torch.cat([images, coarse_masks], dim=1)
            pred_logits, _ = model.forward_with_aux(input_4ch, coarse_masks)

            loss, _, _ = criterion(pred_logits, true_masks)
            batch_iou = calculate_iou(pred_logits, true_masks)
            batch_mba = calculate_mba(pred_logits, true_masks)
            batch_mpa = calculate_mpa(pred_logits, true_masks)
            batch_dice = calculate_dice(pred_logits, true_masks)

            total_loss += loss.item()
            total_iou += batch_iou.item()
            total_mba += batch_mba.item()
            total_mpa += batch_mpa.item()
            total_dice += batch_dice.item()

            if epoch % vis_interval == 0 and batch_idx == 0:
                visualize_pred(images[0], coarse_masks[0], true_masks[0], pred_logits[0], epoch)

            del images, coarse_masks, true_masks, input_4ch, pred_logits, loss
            torch.cuda.empty_cache()

            pbar.set_postfix({
                "loss": f"{total_loss / (batch_idx + 1):.4f}",
                "iou": f"{total_iou / (batch_idx + 1):.4f}",
                "mba": f"{total_mba / (batch_idx + 1):.4f}",
                "mpa": f"{total_mpa / (batch_idx + 1):.4f}",
                "dice": f"{total_dice / (batch_idx + 1):.4f}"
            })

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    avg_mba = total_mba / num_batches
    avg_mpa = total_mpa / num_batches
    avg_dice = total_dice / num_batches
    print(
        f"[Val]   Loss: {avg_loss:.4f} | IOU: {avg_iou:.4f} | mBA: {avg_mba:.4f} | MPA: {avg_mpa:.4f} | Dice: {avg_dice:.4f}")
    return avg_loss, avg_iou, avg_mba, avg_mpa, avg_dice


def validate(model, val_loader, criterion, device, epoch, vis_interval=5):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_mba = 0.0
    total_mpa = 0.0
    total_dice = 0.0
    num_batches = len(val_loader)

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating")
        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(device)
            coarse_masks = batch["coarse_mask"].to(device)
            true_masks = batch["true_mask"].to(device)
            assert len(images.shape) == 4, f"{len(images.shape)}（4）"
            assert len(coarse_masks.shape) == 4, f"{len(coarse_masks.shape)}（4）"

            input_4ch = torch.cat([images, coarse_masks], dim=1)
            pred_logits, _ = model.forward_with_aux(input_4ch, coarse_masks)

            loss, _, _ = criterion(pred_logits, true_masks)
            batch_iou = calculate_iou(pred_logits, true_masks)
            batch_mba = calculate_mba(pred_logits, true_masks)
            batch_mpa = calculate_mpa(pred_logits, true_masks)
            batch_dice = calculate_dice(pred_logits, true_masks)

            total_loss += loss.item()
            total_iou += batch_iou.item()
            total_mba += batch_mba.item()
            total_mpa += batch_mpa.item()
            total_dice += batch_dice.item()

            if epoch % vis_interval == 0 and batch_idx == 0:
                visualize_pred(images[0], coarse_masks[0], true_masks[0], pred_logits[0], epoch)

            del images, coarse_masks, true_masks, input_4ch, pred_logits, loss
            torch.cuda.empty_cache()

            pbar.set_postfix({
                "loss": f"{total_loss / (batch_idx + 1):.4f}",
                "iou": f"{total_iou / (batch_idx + 1):.4f}",
                "mba": f"{total_mba / (batch_idx + 1):.4f}",
                "mpa": f"{total_mpa / (batch_idx + 1):.4f}",
                "dice": f"{total_dice / (batch_idx + 1):.4f}"
            })

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    avg_mba = total_mba / num_batches
    avg_mpa = total_mpa / num_batches
    avg_dice = total_dice / num_batches
    print(
        f"[Val]   Loss: {avg_loss:.4f} | IOU: {avg_iou:.4f} | mBA: {avg_mba:.4f} | MPA: {avg_mpa:.4f} | Dice: {avg_dice:.4f}")
    return avg_loss, avg_iou, avg_mba, avg_mpa, avg_dice


def visualize_pred(image, coarse_mask, true_mask, pred_logit, epoch):
    mean = torch.tensor([0.485, 0.456, 0.406], device=image.device)
    std = torch.tensor([0.229, 0.224, 0.225], device=image.device)
    image_vis = image.permute(1, 2, 0) * std + mean  # (H,W,3)
    image_vis = image_vis.clamp(0, 1).cpu().numpy()

    coarse_vis = coarse_mask.squeeze(0).cpu().numpy()
    true_vis = true_mask.squeeze(0).cpu().numpy()
    pred_vis = (torch.sigmoid(pred_logit[0:1]).squeeze(0) > 0.5).cpu().numpy()

    plt.figure(figsize=(20, 5))
    plt.suptitle(f"Epoch {epoch}", fontsize=14)
    plt.subplot(1, 4, 1)
    plt.imshow(image_vis)
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 4, 2)
    plt.imshow(coarse_vis, cmap="gray")
    plt.title("Optimized Coarse Mask")
    plt.axis("off")
    plt.subplot(1, 4, 3)
    plt.imshow(true_vis, cmap="gray")
    plt.title("True Mask")
    plt.axis("off")
    plt.subplot(1, 4, 4)
    plt.imshow(pred_vis, cmap="gray")
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def training_loop(model, train_loader, val_loader, optimizer, criterion, device, num_epochs):
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 50)

        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)

        val_metrics = validate(model, val_loader, criterion, device, epoch)

        train_history['loss'].append(train_metrics[0])
        train_history['iou'].append(train_metrics[1])
        train_history['mba'].append(train_metrics[2])
        train_history['mpa'].append(train_metrics[3])
        train_history['dice'].append(train_metrics[4])

        train_history['val_loss'].append(val_metrics[0])
        train_history['val_iou'].append(val_metrics[1])
        train_history['val_mba'].append(val_metrics[2])
        train_history['val_mpa'].append(val_metrics[3])
        train_history['val_dice'].append(val_metrics[4])

        save_metrics_to_txt(epoch, train_metrics, val_metrics)

        if epoch % 5 == 0:
            plot_metrics(train_history)

    plot_metrics(train_history)
    print("training_metrics.txt and training_metrics.png")


def evaluate_noise_filter_effect(model, test_loader, device, min_area=30):
    model.eval()
    original_ious = []
    filtered_ious = []

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Evaluating Noise Filter")
        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(device)
            coarse_masks = batch["coarse_mask"].to(device)
            true_masks = batch["true_mask"].to(device)

            input_4ch = torch.cat([images, coarse_masks], dim=1)
            pred_logits, _ = model.forward_with_aux(input_4ch, coarse_masks)

            original_iou = calculate_iou(pred_logits, true_masks)
            original_ious.append(original_iou.item())

            filtered_pred_logits = apply_simple_noise_filter(pred_logits, min_area)
            filtered_iou = calculate_iou(filtered_pred_logits, true_masks)
            filtered_ious.append(filtered_iou.item())

            pbar.set_postfix({
                "orig_iou": f"{np.mean(original_ious):.4f}",
                "filt_iou": f"{np.mean(filtered_ious):.4f}"
            })

    avg_original = np.mean(original_ious)
    avg_filtered = np.mean(filtered_ious)
    improvement = avg_filtered - avg_original

    print(f"\n" + "=" * 50)
    print("")
    print(f"IOU: {avg_original:.4f}")
    print(f"IOU: {avg_filtered:.4f}")
    print(f"{improvement:.4f}")
    print(f"{improvement / avg_original * 100:.2f}%")
    print("=" * 50)

    return avg_original, avg_filtered, improvement


def inference_with_noise_filter(model, image, coarse_mask, device, min_area=30):
    model.eval()
    with torch.no_grad():
        input_4ch = torch.cat([image, coarse_mask], dim=1)

        pred_logits, confidence = model.forward_with_aux(input_4ch, coarse_mask)

        filtered_pred_logits = apply_simple_noise_filter(pred_logits, min_area)

        final_mask = torch.sigmoid(filtered_pred_logits[:, 0:1])

        return final_mask, confidence


def compare_with_and_without_filter(model, test_loader, device, num_samples=5, min_area=30):
    model.eval()

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx >= num_samples:
                break

            images = batch["image"].to(device)
            coarse_masks = batch["coarse_mask"].to(device)
            true_masks = batch["true_mask"].to(device)

            input_4ch = torch.cat([images, coarse_masks], dim=1)
            pred_logits, _ = model.forward_with_aux(input_4ch, coarse_masks)

            pred_mask_no_filter = (torch.sigmoid(pred_logits[:, 0:1]) > 0.5).float()
            iou_no_filter = calculate_iou(pred_logits, true_masks)

            filtered_pred_logits = apply_simple_noise_filter(pred_logits, min_area)
            pred_mask_with_filter = (torch.sigmoid(filtered_pred_logits[:, 0:1]) > 0.5).float()
            iou_with_filter = calculate_iou(filtered_pred_logits, true_masks)

            visualize_comparison(
                images[0], coarse_masks[0], true_masks[0],
                pred_mask_no_filter[0], pred_mask_with_filter[0],
                iou_no_filter.item(), iou_with_filter.item(),
                batch_idx
            )


def visualize_comparison(image, coarse_mask, true_mask, pred_no_filter, pred_with_filter,
                         iou_no_filter, iou_with_filter, sample_idx):
    image = image.cpu()
    coarse_mask = coarse_mask.cpu()
    true_mask = true_mask.cpu()
    pred_no_filter = pred_no_filter.cpu()
    pred_with_filter = pred_with_filter.cpu()

    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    image_vis = image.permute(1, 2, 0) * std + mean
    image_vis = image_vis.clamp(0, 1).numpy()

    coarse_vis = coarse_mask.squeeze(0).numpy()
    true_vis = true_mask.squeeze(0).numpy()
    pred_no_filter_vis = pred_no_filter.squeeze(0).numpy()
    pred_with_filter_vis = pred_with_filter.squeeze(0).numpy()

    plt.figure(figsize=(25, 5))
    plt.suptitle(f"Sample {sample_idx + 1} - Noise Filter Comparison", fontsize=16)

    plt.subplot(1, 5, 1)
    plt.imshow(image_vis)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 5, 2)
    plt.imshow(coarse_vis, cmap="gray")
    plt.title("Coarse Mask")
    plt.axis("off")

    plt.subplot(1, 5, 3)
    plt.imshow(true_vis, cmap="gray")
    plt.title("True Mask")
    plt.axis("off")

    plt.subplot(1, 5, 4)
    plt.imshow(pred_no_filter_vis, cmap="gray")
    plt.title(f"No Filter\nIOU: {iou_no_filter:.4f}")
    plt.axis("off")

    plt.subplot(1, 5, 5)
    plt.imshow(pred_with_filter_vis, cmap="gray")
    plt.title(f"With Filter\nIOU: {iou_with_filter:.4f}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
