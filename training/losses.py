import torch
import torch.nn as nn
import torch.nn.functional as F


class SegRefinerLoss(nn.Module):

    def __init__(self, alpha=0.2, beta=0.4, gamma=0.4):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def _dice_loss(self, pred_logits, true_mask):
        pred = torch.sigmoid(pred_logits)
        intersection = (pred * true_mask).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + true_mask.sum(dim=(1, 2, 3))
        dice = 1 - (2 * intersection + 1e-6) / (union + 1e-6)
        return dice.mean()

    def _gradient_loss(self, pred_logits, true_mask):

        def get_gradient(mask):
            grad_x = mask[:, :, :, 1:] - mask[:, :, :, :-1]
            grad_y = mask[:, :, 1:, :] - mask[:, :, :-1, :]
            return grad_x.abs(), grad_y.abs()

        pred = torch.sigmoid(pred_logits)
        pred_grad_x, pred_grad_y = get_gradient(pred)
        true_grad_x, true_grad_y = get_gradient(true_mask)

        grad_loss = (pred_grad_x - true_grad_x).abs().mean() + (pred_grad_y - true_grad_y).abs().mean()
        return grad_loss

    def forward(self, pred_logits, true_mask):
        pred_mask_logits = pred_logits[:, 0:1, :, :]

        bce_loss = F.binary_cross_entropy_with_logits(pred_mask_logits, true_mask)
        dice_loss = self._dice_loss(pred_mask_logits, true_mask)
        grad_loss = self._gradient_loss(pred_mask_logits, true_mask)

        total_loss = self.beta * bce_loss + self.gamma * dice_loss + self.alpha * grad_loss
        return total_loss, bce_loss, dice_loss