import time
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

# --- 1. Add your labeled test videos here (0 = Alert, 1 = Drowsy) ---
TEST_VIDEOS = [
    ("test_videos/alert_1.mp4", 0),
    ("test_videos/alert_talking.mp4", 0),
    ("test_videos/drowsy_eyes_closed.mp4", 1),
    ("test_videos/drowsy_yawning.mp4", 1),
]

# --- Thresholds ---
EAR_THRESH = 0.25
MAR_THRESH = 0.60
PITCH_THRESH = 0.35       # Head-nodding ratio threshold
TEMPORAL_FRAMES = 15

# --- 2. Load EyeStateCNN ---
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
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EyeStateCNN().to(device)
model.load_state_dict(torch.load("mrl_eye_cnn.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# --- 3. Load MediaPipe FaceLandmarker ---
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# --- 4. Helper Functions ---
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
    # Ratio of nose-to-chin vs forehead-to-chin (drops when head nods down)
    forehead = (lm[10].x * w, lm[10].y * h)
    nose = (lm[1].x * w, lm[1].y * h)
    chin = (lm[152].x * w, lm[152].y * h)
    face_h = math.dist(forehead, chin)
    return math.dist(nose, chin) / face_h if face_h > 0 else 0.5

def predict_cnn_closed(gray, lm, idx, w, h, pad=12):
    xs = [int(lm[i].x * w) for i in idx]
    ys = [int(lm[i].y * h) for i in idx]
    x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
    x2, y2 = min(w, max(xs) + pad), min(h, max(ys) + pad)
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    tensor = transform(Image.fromarray(crop)).unsqueeze(0).to(device)
    with torch.no_grad():
        prob_open = torch.sigmoid(model(tensor)).item()
    return prob_open <= 0.5

# --- 5. Evaluation Loop for Methods A–E ---
def evaluate(method_key, method_name):
    y_true, y_pred, latencies = [], [], []

    for video_path, label in TEST_VIDEOS:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Warning: Could not open {video_path}")
            continue

        closed_cnt = 0
        yawn_cnt = 0
        nod_cnt = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

            pred = 0
            if result.face_landmarks:
                lm = result.face_landmarks[0]
                ear = (calc_ear(lm, LEFT_EYE, w, h) + calc_ear(lm, RIGHT_EYE, w, h)) / 2.0

                if method_key == "A":
                    pred = 1 if ear < EAR_THRESH else 0

                elif method_key == "B":
                    closed_cnt = closed_cnt + 1 if ear < EAR_THRESH else 0
                    pred = 1 if closed_cnt >= TEMPORAL_FRAMES else 0

                elif method_key == "C":
                    mar = calc_mar(lm, w, h)
                    closed_cnt = closed_cnt + 1 if ear < EAR_THRESH else 0
                    yawn_cnt = yawn_cnt + 1 if mar > MAR_THRESH else 0
                    pred = 1 if (closed_cnt >= TEMPORAL_FRAMES or yawn_cnt >= TEMPORAL_FRAMES) else 0

                elif method_key == "D":
                    mar = calc_mar(lm, w, h)
                    pitch = calc_head_pitch_ratio(lm, w, h)
                    closed_cnt = closed_cnt + 1 if ear < EAR_THRESH else 0
                    yawn_cnt = yawn_cnt + 1 if mar > MAR_THRESH else 0
                    nod_cnt = nod_cnt + 1 if pitch < PITCH_THRESH else 0
                    pred = 1 if (closed_cnt >= TEMPORAL_FRAMES or yawn_cnt >= TEMPORAL_FRAMES or nod_cnt >= TEMPORAL_FRAMES) else 0

                elif method_key == "E":
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    l_closed = predict_cnn_closed(gray, lm, LEFT_EYE, w, h)
                    r_closed = predict_cnn_closed(gray, lm, RIGHT_EYE, w, h)
                    mar = calc_mar(lm, w, h)
                    pitch = calc_head_pitch_ratio(lm, w, h)

                    # Adaptive eye-closure: trigger if CNN detects closure OR EAR drops strongly
                    eyes_closed = (l_closed and r_closed) or (ear < (EAR_THRESH - 0.02))
                    closed_cnt = closed_cnt + 1 if eyes_closed else 0
                    yawn_cnt = yawn_cnt + 1 if mar > MAR_THRESH else 0
                    nod_cnt = nod_cnt + 1 if pitch < PITCH_THRESH else 0
                    pred = 1 if (closed_cnt >= TEMPORAL_FRAMES or yawn_cnt >= TEMPORAL_FRAMES or nod_cnt >= TEMPORAL_FRAMES) else 0

            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
            y_true.append(label)
            y_pred.append(pred)

        cap.release()

    if not y_true:
        print(f"No frames processed for {method_name}. Check TEST_VIDEOS paths.")
        return

    acc = accuracy_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred, average="macro")
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    mean_ms = float(np.mean(latencies))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    print(f"{method_name:<35} | {acc:6.2f}% | {f1:6.3f} | {rec:6.3f} | {far:6.3f} | {fps:5.1f} | {mean_ms:6.2f} ms")

if __name__ == "__main__":
    print(f"{'Method':<35} | {'Acc':>7} | {'Mac-F1':>6} | {'Recall':>6} | {'FAR':>6} | {'FPS':>5} | {'Latency':>9}")
    print("-" * 92)
    evaluate("A", "A. Fixed EAR threshold")
    evaluate("B", "B. EAR + temporal closure")
    evaluate("C", "C. EAR + MAR")
    evaluate("D", "D. EAR + MAR + head pose")
    evaluate("E", "E. Adaptive + temporal + classifier")