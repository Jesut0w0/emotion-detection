"""Live webcam emotion detection.

Run from the project root:  python src/webcam.py
Press q in the video window to quit.
"""
import cv2
import numpy as np
from tensorflow import keras

MODEL_PATH = "models/emotion_cnn.keras"
LABELS_PATH = "models/labels.txt"

model = keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH) as f:
    labels = [line.strip() for line in f if line.strip()]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW is faster to open on Windows
if not cap.isOpened():
    raise SystemExit("Could not open the webcam. Close other apps using it and retry.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3,
                                          minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y + h, x:x + w], (48, 48))
        # The model rescales internally, so feed raw 0-255 pixels
        batch = face.astype("float32").reshape(1, 48, 48, 1)
        probs = model.predict(batch, verbose=0)[0]
        idx = int(np.argmax(probs))
        text = f"{labels[idx]} {probs[idx] * 100:.0f}%"

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, text, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Emotion detection (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
