import torch


def evaluate(model, loader, criterion, device):

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predicted = outputs.argmax(dim=1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    if val_total == 0:
        raise ValueError("Validation/Test DataLoader is empty!")

    val_loss = val_loss / val_total
    val_accuracy = 100 * val_correct / val_total

    return val_loss, val_accuracy