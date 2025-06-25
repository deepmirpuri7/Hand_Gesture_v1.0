import cv2
import numpy as np
import os
import json
from tensorflow.keras.models import load_model

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "model/gesture_model.h5"
LABEL_PATH = "model/labels.json"
IMAGE_SIZE = (64, 64)

# -------------------------------
# Load labels
# -------------------------------
with open(LABEL_PATH, "r") as f:
    index_to_label = json.load(f)
index_to_label = {int(k): v for k, v in index_to_label.items()}

# -------------------------------
# Load model
# -------------------------------
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)

# -------------------------------
# Start webcam
# -------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("[ERROR] Could not access the webcam.")
    exit()

print("[INFO] Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)
    x1, y1, x2, y2 = 100, 100, 300, 300
    roi = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    resized = cv2.resize(gray, IMAGE_SIZE)
    normalized = resized / 255.0
    reshaped = normalized.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 1)

    preds = model.predict(reshaped)
    confidence = np.max(preds)
    label_index = np.argmax(preds)

    label_full = index_to_label.get(label_index, "unknown")
    predicted_label = label_full.split('_')[1] if '_' in label_full else label_full

    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, f"{predicted_label} ({confidence:.2f})",
                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)
    cv2.imshow("Preprocessed Input", resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
