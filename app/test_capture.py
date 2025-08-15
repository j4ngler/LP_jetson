import cv2
import os
import datetime
from app.config import IMG_DIR

os.makedirs(IMG_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open webcam!")
    exit()

ret, frame = cap.read()
if not ret:
    print("Failed to capture frame")
else:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(IMG_DIR, f"capture_{ts}.jpg")
    cv2.imwrite(filename, frame)
    print(f"[SAVED] {filename}")

cap.release()

