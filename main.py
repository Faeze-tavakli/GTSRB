import os

from common.dataset import get_dataloaders
from common.evaluate import evaluate
from common.train import train_one_epoch

from models.resnet import ResNet18

import torch
import torch.nn as nn
import torch.optim as optim


# 2. Project Path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "best_model_GTSRB.pth")


# 3. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# 4. Load Dataset
train_loader, val_loader, test_loader = get_dataloaders(
    img_size=96,
    batch_size=64
)


# 5. Create Model
model = ResNet18().to(device)


# 6. Loss Function
criterion = nn.CrossEntropyLoss()


# 7. Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)


# 8. Learning Rate Scheduler
scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=30,
    gamma=0.1
)


# 9. Training Settings
num_epochs = 20
best_val_accuracy = 0.0


# 10. Training Loop
for epoch in range(num_epochs):

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    # Validation
    val_loss, val_accuracy = evaluate(
        model,
        val_loader,
        criterion,
        device
    )

    scheduler.step()

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.2f}%"
    )

    # Save Best Model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print(
            f"--> Best model saved with Val Accuracy: "
            f"{best_val_accuracy:.2f}%"
        )


# 11. Testing Best Model
print("\n--- Testing Best Model ---")

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

test_loss, test_accuracy = evaluate(
    model,
    test_loader,
    criterion,
    device
)

print(
    f"Final Test Loss: {test_loss:.4f} | "
    f"Test Acc: {test_accuracy:.2f}%"
)