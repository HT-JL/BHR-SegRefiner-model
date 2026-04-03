import torch


def evaluate(model, dataloader, criterion, device):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            outputs = model(images, masks)
            loss = criterion(outputs, masks)
            epoch_loss += loss.item()
    return epoch_loss / len(dataloader)
