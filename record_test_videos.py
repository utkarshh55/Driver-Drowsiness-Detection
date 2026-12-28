import os
import time
import cv2

os.makedirs("test_videos", exist_ok=True)

CLIPS = [
    ("test_videos/alert_1.mp4", "ALERT: Look at camera normally & blink naturally"),
    ("test_videos/alert_talking.mp4", "ALERT: Talk & move head slightly"),
    ("test_videos/drowsy_eyes_closed.mp4", "DROWSY: Keep eyes closed (act sleepy)"),
    ("test_videos/drowsy_yawning.mp4", "DROWSY: Yawn repeatedly / nod head down"),
]

DURATION_SEC = 10
FPS = 20.0

# Use DirectShow on Windows to avoid MSMF error -1072873822
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Close other apps using the camera and retry.")

# Warm up camera and read actual frame size
ret, test_frame = cap.read()
if not ret:
    cap.release()
    raise RuntimeError("Webcam opened but failed to grab a frame.")

h, w = test_frame.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

for filename, instruction in CLIPS:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        display = frame.copy()
        cv2.putText(display, instruction, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(display, "Press SPACE to start 10s recording (Q to quit)", (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Recorder", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            break
        elif key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit

    out = cv2.VideoWriter(filename, fourcc, FPS, (w, h))
    frames_written = 0
    start = time.time()

    while time.time() - start < DURATION_SEC:
        ret, frame = cap.read()
        if not ret:
            continue
        out.write(frame)
        frames_written += 1

        remaining = max(0.0, DURATION_SEC - (time.time() - start))
        display = frame.copy()
        cv2.putText(display, f"REC {filename} ({remaining:.1f}s)", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Recorder", display)
        cv2.waitKey(1)

    out.release()
    print(f"Saved: {filename} ({frames_written} frames)")

cap.release()
cv2.destroyAllWindows()
print("All 4 test videos recorded! Now run: python evaluate_all.py")