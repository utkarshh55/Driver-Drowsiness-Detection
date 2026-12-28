import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 1. Dataset Path (Apne Kaggle ya local folder ke hisaab se update karein)
DATA_DIR = "/kaggle/input/datasets/prasadvpatil/mrl-dataset/train"  # ya "./mrl-dataset/train"
EPOCHS = 50
BATCH_SIZE = 64
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# 2. Transforms (Paper ke hisaab se: 64x64 grayscale + flip & rotation)
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

# 3. 80/20 Train-Validation Split (No augmentation on validation)
full_train_ds = datasets.ImageFolder(DATA_DIR, transform=train_transform)
full_val_ds = datasets.ImageFolder(DATA_DIR, transform=val_transform)

num_samples = len(full_train_ds)
indices = torch.randperm(num_samples, generator=torch.Generator().manual_seed(42)).tolist()
split = int(0.8 * num_samples)

train_ds = Subset(full_train_ds, indices[:split])
val_ds = Subset(full_val_ds, indices[split:])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
print(f"Classes: {full_train_ds.classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")

# 4. 3-Block EyeStateCNN Model
class EyeStateCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = EyeStateCNN().to(DEVICE)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

# 5. Training Loop
train_accs, val_accs = [], []
best_val_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    correct, total, running_loss = 0, 0, 0.0
    for imgs, labels in train_loader:
        imgs = imgs.to(DEVICE)
        labels = labels.float().unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = 100.0 * correct / total

    # Validation
    model.eval()
    val_correct, val_total, val_loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            outputs = model(imgs)
            val_loss_sum += criterion(outputs, labels).item() * imgs.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss_sum / val_total
    val_acc = 100.0 * val_correct / val_total
    scheduler.step(val_loss)

    train_accs.append(train_acc)
    val_accs.append(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "mrl_eye_cnn.pth")

    print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

# 6. Plot Training vs. Validation Accuracy (IEEE Style, 300 DPI)
epochs_range = list(range(1, EPOCHS + 1))
plt.figure(figsize=(6.0, 3.6), dpi=300)
plt.plot(epochs_range, train_accs, color="#1f77b4", linewidth=1.8, label="Training Accuracy")
plt.plot(epochs_range, val_accs, color="#d62728", linewidth=1.8, linestyle="--", label="Validation Accuracy")
plt.title("EyeStateCNN Training vs. Validation Accuracy (50 Epochs)", fontsize=10.5, fontweight="bold")
plt.xlabel("Epoch", fontsize=10)
plt.ylabel("Accuracy (%)", fontsize=10)
plt.ylim(min(min(train_accs), min(val_accs)) - 1.0, 100.5)
plt.grid(True, linestyle="--", alpha=0.45)
plt.legend(loc="lower right", fontsize=9, frameon=True)
plt.tight_layout()
plt.savefig("training_validation_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()
print(f"\nDone! Best Val Acc: {best_val_acc:.2f}% | Saved: training_validation_accuracy.png")