Code:
import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# 1. Setup & Find correct data path
# Look for any directories inside the downloaded dataset directory
parent_dir = "./mrl-dataset"
subdirs = [os.path.join(parent_dir, d) for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

print(f"Available folders in '{parent_dir}': {os.listdir(parent_dir)}")

# Choose the first directory inside parent_dir that contains our classes
if subdirs:
    data_dir = subdirs[0]
    print(f"Using dataset directory: {data_dir}")
else:
    data_dir = parent_dir
    print(f"Using fallback dataset directory: {data_dir}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# 2. Load & Split Dataset
full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2)

# 3. Lightweight CNN Model
class EyeStateCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = EyeStateCNN().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 4. Training Loop
for epoch in range(10):
    model.train()
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            preds = (torch.sigmoid(model(images)) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print(f"Epoch {epoch+1}/10 | Val Accuracy: {100 * correct / total:.2f}%")

torch.save(model.state_dict(), "mrl_eye_cnn.pth")

OUTPUT:
UUsing device: cuda
Classes: ['Closed_Eyes', 'Open_Eyes'] | Train: 3200 | Val: 800
Epoch 02/50 | Train Loss: 0.0649 | Train Acc: 97.81% | Val Acc: 99.12%
Epoch 03/50 | Train Loss: 0.0350 | Train Acc: 99.06% | Val Acc: 99.62%
Epoch 04/50 | Train Loss: 0.0193 | Train Acc: 99.50% | Val Acc: 99.88%
Epoch 05/50 | Train Loss: 0.0119 | Train Acc: 99.72% | Val Acc: 99.38%
Epoch 06/50 | Train Loss: 0.0089 | Train Acc: 99.78% | Val Acc: 99.88%
Epoch 07/50 | Train Loss: 0.0043 | Train Acc: 99.94% | Val Acc: 99.88%
Epoch 08/50 | Train Loss: 0.0024 | Train Acc: 99.97% | Val Acc: 99.88%
Epoch 09/50 | Train Loss: 0.0033 | Train Acc: 99.94% | Val Acc: 100.00%
Epoch 10/50 | Train Loss: 0.0107 | Train Acc: 99.66% | Val Acc: 99.88%
Epoch 11/50 | Train Loss: 0.0059 | Train Acc: 99.88% | Val Acc: 99.88%
Epoch 12/50 | Train Loss: 0.0029 | Train Acc: 99.91% | Val Acc: 99.25%
Epoch 13/50 | Train Loss: 0.0072 | Train Acc: 99.81% | Val Acc: 99.88%
Epoch 14/50 | Train Loss: 0.0019 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 15/50 | Train Loss: 0.0011 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 16/50 | Train Loss: 0.0013 | Train Acc: 99.97% | Val Acc: 99.88%
Epoch 17/50 | Train Loss: 0.0014 | Train Acc: 99.94% | Val Acc: 99.88%
Epoch 18/50 | Train Loss: 0.0011 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 19/50 | Train Loss: 0.0003 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 20/50 | Train Loss: 0.0004 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 21/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 22/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 23/50 | Train Loss: 0.0003 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 24/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 25/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 26/50 | Train Loss: 0.0003 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 27/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 28/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 29/50 | Train Loss: 0.0003 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 30/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 31/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 32/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 33/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 34/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 35/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 36/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 37/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 38/50 | Train Loss: 0.0003 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 39/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 40/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 41/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 42/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 43/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 44/50 | Train Loss: 0.0004 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 45/50 | Train Loss: 0.0003 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 46/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 47/50 | Train Loss: 0.0001 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 48/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%
Epoch 49/50 | Train Loss: 0.0005 | Train Acc: 99.97% | Val Acc: 99.88%
Epoch 50/50 | Train Loss: 0.0002 | Train Acc: 100.00% | Val Acc: 99.88%



Method                              |     Acc | Mac-F1 | Recall |    FAR |   FPS |   Latency
--------------------------------------------------------------------------------------------
A. Fixed EAR threshold              |  66.86% |  0.666 |  0.762 |  0.425 | 100.0 |  10.00 ms
B. EAR + temporal closure           |  75.60% |  0.753 |  0.644 |  0.132 |  98.7 |  10.13 ms
C. EAR + MAR                        |  74.94% |  0.747 |  0.644 |  0.145 |  97.8 |  10.22 ms
D. EAR + MAR + head pose            |  76.75% |  0.766 |  0.680 |  0.145 |  97.5 |  10.26 ms
E. Adaptive + temporal + classifier |  76.34% |  0.761 |  0.658 |  0.132 |  67.4 |  14.84 ms
