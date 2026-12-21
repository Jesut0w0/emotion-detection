"""Live webcam emotion detection (optimised for speed).

Run from the project root:  python src/webcam.py
Press q in the video window to quit.
"""
import time

import cv2
import numpy as np
from tensorflow import keras

MODEL_PATH = "models/emotion_cnn.keras"
LABELS_PATH = "models/labels.txt"
PREDICT_EVERY = 3     # run the CNN every N frames (higher = faster, laggier labels)
DETECT_SCALE = 0.5    # detect faces on a half-size image (smaller = faster)

model = keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH) as f:
    labels = [line.strip() for line in f if line.strip()]

# Warm-up call: the first prediction is always slow
model(np.zeros((1, 48, 48, 1), dtype="float32"), training=False)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)    # lower resolution = faster
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    raise SystemExit("Could not open the webcam. Close other apps using it and retry.")

frame_i = 0
last_texts = []
prev_time = time.perf_counter()
inv = 1 / DETECT_SCALE

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces on a shrunken copy, then scale the boxes back up
    small = cv2.resize(gray, None, fx=DETECT_SCALE, fy=DETECT_SCALE)
    found = face_cascade.detectMultiScale(small, scaleFactor=1.2,
                                          minNeighbors=5, minSize=(30, 30))
    faces = [(int(x * inv), int(y * inv), int(w * inv), int(h * inv))
             for (x, y, w, h) in found]

    if not faces:
        last_texts = []
    elif frame_i % PREDICT_EVERY == 0 or len(faces) != len(last_texts):
        # One batched call for all faces; calling the model directly is
        # much faster than model.predict() for small inputs
        batch = np.stack([cv2.resize(gray[y:y + h, x:x + w], (48, 48))
                          for (x, y, w, h) in faces]).astype("float32")[..., None]
        probs = model(batch, training=False).numpy()
        last_texts = [f"{labels[int(p.argmax())]} {p.max() * 100:.0f}%" for p in probs]

    for (x, y, w, h), text in zip(faces, last_texts):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, text, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    now = time.perf_counter()
    cv2.putText(frame, f"{1 / (now - prev_time):.0f} FPS", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    prev_time = now
    frame_i += 1

    cv2.imshow("Emotion detection (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
