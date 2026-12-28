import os
import urllib.request
import cv2
import math
import time
import threading
import winsound
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from torchvision import transforms
from PIL import Image

# --- Configuration Thresholds ---
EAR_THRESHOLD = 0.23      # Below this = eyes closed (raise to 0.25 if too strict)
CNN_OPEN_THRESHOLD = 0.50 # Below this = CNN says closed
EYE_CLOSED_FRAMES = 12    # Consecutive closed frames before beeping
YAWN_MAR_THRESHOLD = 0.60 # Mouth Aspect Ratio threshold for yawning
YAWN_FRAMES = 12          # Consecutive yawn frames before beeping
BEEP_COOLDOWN = 1.0       # Seconds between beeps

# 1. Exact same model architecture used during training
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

# 2. Load trained weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EyeStateCNN().to(device)
model.load_state_dict(torch.load("mrl_eye_cnn.pth", map_location=device))
model.eval()

# 3. Match training preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# 4. Non-blocking beep helper (Windows)
last_beep_time = 0

def trigger_beep(freq=1000, duration=400):
    global last_beep_time
    now = time.time()
    if now - last_beep_time >= BEEP_COOLDOWN:
        last_beep_time = now
        threading.Thread(target=winsound.Beep, args=(freq, duration), daemon=True).start()

# 5. Load MediaPipe FaceLandmarker
LANDMARKER_PATH = "face_landmarker.task"
if not os.path.exists(LANDMARKER_PATH):
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    urllib.request.urlretrieve(url, LANDMARKER_PATH)

base_options = python.BaseOptions(model_asset_path=LANDMARKER_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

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

def get_eye_box(lm, idx, w, h, pad=14):
    xs = [int(lm[i].x * w) for i in idx]
    ys = [int(lm[i].y * h) for i in idx]
    return max(0, min(xs) - pad), max(0, min(ys) - pad), min(w, max(xs) + pad), min(h, max(ys) + pad)

def predict_cnn_open_prob(gray, box):
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return 1.0
    tensor = transform(Image.fromarray(crop)).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.sigmoid(model(tensor)).item()

# 6. Main Webcam Loop (using CAP_DSHOW for Windows stability)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
closed_counter = 0
yawn_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if result.face_landmarks:
        lm = result.face_landmarks[0]

        # --- Eye State (Hybrid EAR + CNN) ---
        left_ear = calc_ear(lm, LEFT_EYE, w, h)
        right_ear = calc_ear(lm, RIGHT_EYE, w, h)
        avg_ear = (left_ear + right_ear) / 2.0

        left_box = get_eye_box(lm, LEFT_EYE, w, h)
        right_box = get_eye_box(lm, RIGHT_EYE, w, h)

        left_prob = predict_cnn_open_prob(gray, left_box)
        right_prob = predict_cnn_open_prob(gray, right_box)

        left_closed = (left_ear < EAR_THRESHOLD) or (left_prob <= CNN_OPEN_THRESHOLD)
        right_closed = (right_ear < EAR_THRESHOLD) or (right_prob <= CNN_OPEN_THRESHOLD)

        for box, is_closed, prob in [(left_box, left_closed, left_prob), (right_box, right_closed, right_prob)]:
            color = (0, 0, 255) if is_closed else (0, 255, 0)
            label = f"Closed" if is_closed else f"Open ({prob:.2f})"
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            cv2.putText(frame, label, (box[0], box[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if left_closed and right_closed:
            closed_counter += 1
        else:
            closed_counter = 0

        if closed_counter >= EYE_CLOSED_FRAMES:
            cv2.putText(frame, "DROWSY! EYES CLOSED", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            trigger_beep(freq=1200, duration=500)

        # --- Yawning Detection (MAR) ---
        mar = calc_mar(lm, w, h)
        if mar > YAWN_MAR_THRESHOLD:
            yawn_counter += 1
        else:
            yawn_counter = 0

        if yawn_counter >= YAWN_FRAMES:
            cv2.putText(frame, "YAWNING DETECTED!", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)
            trigger_beep(freq=800, duration=400)

        # Live debug stats at bottom-left
        cv2.putText(frame, f"EAR: {avg_ear:.2f} | MAR: {mar:.2f}", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Drowsiness & Yawn Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()