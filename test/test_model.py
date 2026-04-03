# test/test_model.py
import torch
from tqdm import tqdm
from training.metrics import calculate_iou, calculate_mba
from training.losses import SegRefinerLoss


def test_model(model, test_loader, device):
    model.eval()
    criterion = SegRefinerLoss(alpha=1.0)
    total_loss = 0.0
    total_iou = 0.0
    total_mba = 0.0
    num_batches = len(test_loader)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images = batch["image"].to(device)
            coarse_masks = batch["coarse_mask"].to(device)
            true_masks = batch["true_mask"].to(device)

            pred_masks, confidence = model.forward_with_aux(images, coarse_masks)
            loss, _, _ = criterion(pred_masks, true_masks)
            batch_iou = calculate_iou(pred_masks, true_masks)
            batch_mba = calculate_mba(pred_masks, true_masks)

            total_loss += loss.item()
            total_iou += batch_iou
            total_mba += batch_mba

            del images, coarse_masks, true_masks, pred_masks, confidence, loss

    avg_test_loss = total_loss / num_batches
    avg_test_iou = total_iou / num_batches
    avg_test_mba = total_mba / num_batches

    print(f"\n[Test]  Loss: {avg_test_loss:.4f} | IOU: {avg_test_iou:.4f} | mBA: {avg_test_mba:.4f}")
    return avg_test_loss, avg_test_iou, avg_test_mba