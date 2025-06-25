#hi this is deep
#this is a partial success
'''The imagepredict file works, using an image frame from the dataset. 
The predict.py file opens the webcam, showing partial success rate. 
Hi.py tests the labels, which were initially not working.
This is a test, which was successful partially. 
'''


import os
import cv2
import numpy as np
import json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# -------------------------------
# Config
# -------------------------------
DATASET_PATH = "leapGestRecog"
IMG_SIZE = 64

# -------------------------------
# Load and preprocess images
# -------------------------------
images = []
labels = []
gesture_folders = set()

print("[INFO] Loading dataset...")

for user_folder in os.listdir(DATASET_PATH):
    user_path = os.path.join(DATASET_PATH, user_folder)
    if not os.path.isdir(user_path):
        continue

    for gesture_folder in os.listdir(user_path):
        gesture_path = os.path.join(user_path, gesture_folder)
        if not os.path.isdir(gesture_path):
            continue

        label = gesture_folder
        if label not in gesture_folders:
            gesture_folders.add(label)

        for img_file in os.listdir(gesture_path):
            img_path = os.path.join(gesture_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"[WARNING] Failed to load {img_path}")
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0

            images.append(img)
            labels.append(label)

# -------------------------------
# Encode labels
# -------------------------------
gesture_folders = sorted(list(gesture_folders))
label_to_index = {label: idx for idx, label in enumerate(gesture_folders)}
index_to_label = {idx: label for label, idx in label_to_index.items()}

with open("model/labels.json", "w") as f:
    json.dump(index_to_label, f)

y = np.array([label_to_index[lbl] for lbl in labels])
y = to_categorical(y)

X = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# -------------------------------
# Train/test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Build CNN model
# -------------------------------
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(gesture_folders), activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# -------------------------------
# Train the model
# -------------------------------
print("[INFO] Training model...")
model.fit(X_train, y_train, epochs=30, validation_data=(X_test, y_test))
val_loss, val_acc = model.evaluate(X_test, y_test)
print(f"[INFO] Validation Accuracy: {val_acc:.2f}")

# -------------------------------
# Save the model
# -------------------------------
os.makedirs("model", exist_ok=True)
model.save("model/gesture_model.h5")
print("[INFO] Model saved as model/gesture_model.h5")
