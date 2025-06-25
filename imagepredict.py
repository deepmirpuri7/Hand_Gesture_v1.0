import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "model/gesture_model.h5"

IMAGE_PATH = "leapGestRecog/08/10_down/frame_08_10_0003.png"

IMAGE_SIZE = (64, 64)

# -------------------------------
# Load Model
# -------------------------------
model = load_model(MODEL_PATH)

# -------------------------------
# Build Label Map
# -------------------------------
DATASET_PATH = "leapGestRecog"
gesture_labels = set()

for user_folder in os.listdir(DATASET_PATH):
    user_path = os.path.join(DATASET_PATH, user_folder)
    if not os.path.isdir(user_path):
        continue
    for gesture_folder in os.listdir(user_path):
        if "_" in gesture_folder:
            gesture_labels.add(gesture_folder)

gesture_labels = sorted(list(gesture_labels))  # e.g., ['01_palm', ...]
index_to_label = {i: label for i, label in enumerate(gesture_labels)}

# -------------------------------
# Load and preprocess image
# -------------------------------
img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"[ERROR] Could not load image: {IMAGE_PATH}")

img = cv2.resize(img, IMAGE_SIZE)
normalized = img / 255.0
reshaped = normalized.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 1)

# -------------------------------
# Predict
# -------------------------------
preds = model.predict(reshaped)
confidence = np.max(preds)
label_index = np.argmax(preds)
label_full = index_to_label.get(label_index, "unknown")
predicted_label = label_full.split('_')[1] if '_' in label_full else label_full

# -------------------------------
# Display result
# -------------------------------
print(f"[RESULT] Predicted gesture: {predicted_label} (confidence: {confidence:.2f})")

cv2.imshow("Input Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
