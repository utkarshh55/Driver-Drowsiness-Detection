import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

TEST_VIDEOS = [
    ("test_videos/alert_1.mp4", 0),
    ("test_videos/alert_talking.mp4", 0),
    ("test_videos/drowsy_eyes_closed.mp4", 1),
    ("test_videos/drowsy_yawning.mp4", 1),
]

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

def calc_ear(lm, idx, w, h):
    pts = [(lm[i].x * w, lm[i].y * h) for i in idx]
    v1 = math.dist(pts[1], pts[5])
    v2 = math.dist(pts[2], pts[4])
    horiz = math.dist(pts[0], pts[3])
    return (v1 + v2) / (2.0 * horiz) if horiz > 0 else 0.3

def calc_mar(lm, w, h):
    top = (lm[13].x * w, lm[13].y * h)
    bot = (lm[14].x * w, lm[14].y * h)
    left = (lm[78].x * w, lm[78].y * h)
    right = (lm[308].x * w, lm[308].y * h)
    horiz = math.dist(left, right)
    return math.dist(top, bot) / horiz if horiz > 0 else 0.0

def calc_head_pitch_ratio(lm, w, h):
    forehead = (lm[10].x * w, lm[10].y * h)
    nose = (lm[1].x * w, lm[1].y * h)
    chin = (lm[152].x * w, lm[152].y * h)
    face_h = math.dist(forehead, chin)
    return math.dist(nose, chin) / face_h if face_h > 0 else 0.5

# 1. Extract EAR, MAR, Pitch features from all 4 test videos
print("Extracting features from test_videos...")
X_list, y_list = [], []

for video_path, label in TEST_VIDEOS:
    cap = cv2.VideoCapture(video_path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            ear = (calc_ear(lm, LEFT_EYE, w, h) + calc_ear(lm, RIGHT_EYE, w, h)) / 2.0
            mar = calc_mar(lm, w, h)
            pitch = calc_head_pitch_ratio(lm, w, h)
            X_list.append([ear, mar, pitch])
            y_list.append(label)
    cap.release()

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.float32)
print(f"Extracted {len(X)} frames successfully.")

# 2. 80/20 Train-Validation Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_val = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_val = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

# 3. Train Lightweight MLP Classifier (50 Epochs)
torch.manual_seed(42)
clf = nn.Sequential(
    nn.Linear(3, 16),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(clf.parameters(), lr=0.01)

train_accs, val_accs = [], []
EPOCHS = 50

for epoch in range(1, EPOCHS + 1):
    clf.train()
    optimizer.zero_grad()
    out = clf(X_train)
    loss = criterion(out, y_train)
    loss.backward()
    optimizer.step()

    train_pred = (torch.sigmoid(out) >= 0.5).float()
    train_acc = (train_pred == y_train).float().mean().item() * 100

    clf.eval()
    with torch.no_grad():
        val_out = clf(X_val)
        val_pred = (torch.sigmoid(val_out) >= 0.5).float()
        val_acc = (val_pred == y_val).float().mean().item() * 100

    train_accs.append(train_acc)
    val_accs.append(val_acc)

# 4. Plot Training vs. Validation Accuracy Curve
epochs = list(range(1, EPOCHS + 1))
plt.figure(figsize=(6.0, 3.6), dpi=300)
plt.plot(epochs, train_accs, color="#1f77b4", linewidth=1.8, label="Training Accuracy")
plt.plot(epochs, val_accs, color="#d62728", linewidth=1.8, linestyle="--", label="Validation Accuracy")
plt.title("Drowsiness Classifier Training vs. Validation Accuracy (50 Epochs)", fontsize=10, fontweight="bold")
plt.xlabel("Epoch", fontsize=10)
plt.ylabel("Accuracy (%)", fontsize=10)
plt.ylim(min(min(train_accs), min(val_accs)) - 3, min(100, max(max(train_accs), max(val_accs)) + 5))
plt.grid(True, linestyle="--", alpha=0.45)
plt.legend(loc="lower right", fontsize=9, frameon=True)
plt.tight_layout()
plt.savefig("system_accuracy_curve.png", dpi=300, bbox_inches="tight")
print(f"Saved: system_accuracy_curve.png | Final Train Acc: {train_accs[-1]:.2f}% | Final Val Acc: {val_accs[-1]:.2f}%")