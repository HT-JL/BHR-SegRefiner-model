import torch
from tqdm import tqdm
from training.metrics import calculate_iou, calculate_mba


def train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, accumulate_steps=4):
    model.train()
    total_loss = 0.0
    total_iou = 0.0
    total_mba = 0.0
    num_batches = len(train_loader)

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(tqdm(train_loader, desc="Training")):
        images = batch["image"].to(device)          # (B, 3, 256, 256)
        coarse_masks = batch["coarse_mask"].to(device)  # (B, 1, 256, 256)
        true_masks = batch["true_mask"].to(device)   # (B, 1, 256, 256)

        with torch.amp.autocast(device_type=device.type):
            pred_masks, confidence = model.forward_with_aux(images, coarse_masks)
            loss, bce_loss, texture_loss = criterion(pred_masks, true_masks)
            loss = loss / accumulate_steps

        scaler.scale(loss).backward()

        if (batch_idx + 1) % accumulate_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulate_steps
        pred_masks_binary = torch.sigmoid(pred_masks) > 0.5
        batch_iou = calculate_iou(pred_masks_binary.float(), true_masks)
        batch_mba = calculate_mba(pred_masks_binary.float(), true_masks)
        total_iou += batch_iou
        total_mba += batch_mba

        del images, coarse_masks, true_masks, pred_masks, confidence, loss
        torch.cuda.empty_cache()

    avg_loss = total_loss / num_batches
    avg_iou = total_iou / num_batches
    avg_mba = total_mba / num_batches

    print(f"[Train] Loss: {avg_loss:.4f} | IOU: {avg_iou:.4f} | mBA: {avg_mba:.4f}")

    return avg_loss, avg_iou, avg_mba


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_bce_loss = 0.0
    total_texture_loss = 0.0
    num_batches = len(val_loader)

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            images = batch["image"].to(device)
            coarse_masks = batch["mask"].to(device)

            pred_mask, confidence = model.forward_with_aux(images, coarse_masks)

            loss, bce_loss, texture_loss = criterion(pred_mask, coarse_masks)

            total_loss += loss.item()
            total_bce_loss += bce_loss.item()
            total_texture_loss += texture_loss.item()

    avg_loss = total_loss / num_batches
    avg_bce = total_bce_loss / num_batches
    avg_texture = total_texture_loss / num_batches

    print(f"Val Loss: {avg_loss:.4f} (BCE: {avg_bce:.4f}, Texture: {avg_texture:.4f})")
    return avg_loss
