import torch


def calculate_iou(pred_mask: torch.Tensor, true_mask: torch.Tensor, threshold: float = 0.5) -> float:
    pred_bin = (pred_mask > threshold).float()
    intersection = (pred_bin * true_mask).sum(dim=(1, 2, 3))  # (B,)
    union = (pred_bin + true_mask - pred_bin * true_mask).sum(dim=(1, 2, 3))  # (B,)
    iou_per_sample = torch.where(
        union == 0,
        torch.tensor(1.0, device=pred_mask.device),
        intersection / union
    )
    return iou_per_sample.mean().item()


def calculate_mba(pred_mask: torch.Tensor, true_mask: torch.Tensor, threshold: float = 0.5) -> float:
    pred_bin = (pred_mask > threshold).float()
    B = pred_mask.shape[0]

    pred_flat = pred_bin.view(B, -1)
    true_flat = true_mask.view(B, -1)

    TP = (pred_flat * true_flat).sum(dim=1)
    TN = ((1 - pred_flat) * (1 - true_flat)).sum(dim=1)
    FP = (pred_flat * (1 - true_flat)).sum(dim=1)
    FN = ((1 - pred_flat) * true_flat).sum(dim=1)

    sensitivity = torch.where(
        (TP + FN) == 0,
        torch.tensor(1.0, device=pred_mask.device),
        TP / (TP + FN)
    )
    specificity = torch.where(
        (TN + FP) == 0,
        torch.tensor(1.0, device=pred_mask.device),
        TN / (TN + FP)
    )

    return ((sensitivity + specificity) / 2).mean().item()
