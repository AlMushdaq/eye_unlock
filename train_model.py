import cv2
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier
from joblib import dump

DATA_DIR = "data"
MODEL_PATH = "model.joblib"

faces = []
labels = []

for file in os.listdir(DATA_DIR):
    if file.endswith(".jpg"):
        img = cv2.imread(os.path.join(DATA_DIR, file))
        if img is not None:
            img = cv2.resize(img, (64, 64))
            faces.append(img.flatten())
            labels.append("me")

if len(faces) == 0:
    print("❌ No images found in data/. Capture images first.")
    exit()

X = np.array(faces)
y = np.array(labels)

model = KNeighborsClassifier(n_neighbors=1)
model.fit(X, y)
dump(model, MODEL_PATH)
print(f"✅ Model trained and saved as {MODEL_PATH}")
