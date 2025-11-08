import cv2
import mediapipe as mp
import numpy as np
import os
import joblib
from sklearn.neighbors import KNeighborsClassifier

DATA_DIR = "data"
MODEL_PATH = "model.joblib"
FILE_PATH = r"C:\Users\mkses\Documents\don't-open-it.txt"  # Change this

os.makedirs(DATA_DIR, exist_ok=True)

mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

detector = mp_face_detection.FaceDetection(min_detection_confidence=0.6)
cap = cv2.VideoCapture(0)
print("Press '1' to capture your face for training, 'q' to quit.")

captured = 0
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x, y, width, height = int(bboxC.xmin * w), int(bboxC.ymin * h), \
                                  int(bboxC.width * w), int(bboxC.height * h)
            face = frame[y:y + height, x:x + width]

            if face.size != 0:
                face_resized = cv2.resize(face, (64, 64))
                cv2.imshow("Detected Face", face_resized)

                # Predict using trained model
                if model is not None:
                    face_flat = face_resized.flatten().reshape(1, -1)
                    pred = model.predict(face_flat)[0]
                    if pred == "me":
                        cv2.putText(frame, "Access Granted ✅", (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        os.startfile(FILE_PATH)
                        break

            mp_drawing.draw_detection(frame, detection)

    cv2.imshow("Eye Unlock", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('1'):  # Capture your face
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x, y, width, height = int(bboxC.xmin * w), int(bboxC.ymin * h), \
                                      int(bboxC.width * w), int(bboxC.height * h)
                face = frame[y:y + height, x:x + width]
                if face.size != 0:
                    face_resized = cv2.resize(face, (64, 64))
                    file_path = os.path.join(DATA_DIR, f"me_{captured}.jpg")
                    cv2.imwrite(file_path, face_resized)
                    captured += 1
                    print(f"✅ Captured image {captured}")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
