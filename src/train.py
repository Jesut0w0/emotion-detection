"""Facial emotion CNN trained on FER-2013 (48x48 grayscale, 7 classes).

Local:  python src/train.py            (expects data/train and data/test)
Kaggle: set DATA_DIR to the attached dataset, e.g.
        os.environ["DATA_DIR"] = "/kaggle/input/fer2013"
Quick smoke test: set EPOCHS=2 (PowerShell: $env:EPOCHS=2)
"""
import os

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else "models"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = (48, 48)
BATCH = 64
EPOCHS = int(os.environ.get("EPOCHS", 40))
SEED = 42

# ---------- Data ----------
common = dict(image_size=IMG_SIZE, color_mode="grayscale",
              batch_size=BATCH, label_mode="int")

train_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"), validation_split=0.1,
    subset="training", seed=SEED, **common)
val_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"), validation_split=0.1,
    subset="validation", seed=SEED, **common)
test_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"), shuffle=False, **common)

class_names = train_ds.class_names
n_classes = len(class_names)
print("Classes:", class_names)

# Class weights counter the imbalance (e.g. "disgust" has far fewer images)
y_train = np.concatenate([y.numpy() for _, y in train_ds])
weights = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_train)
class_weight = dict(enumerate(weights))
print("Class weights:", {class_names[i]: round(w, 2) for i, w in class_weight.items()})

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_pf = test_ds.cache().prefetch(AUTOTUNE)

# ---------- Model ----------
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
])


def conv_block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(0.25)(x)


inputs = keras.Input(shape=(*IMG_SIZE, 1))
x = augment(inputs)  # only active during training
x = layers.Rescaling(1 / 255)(x)
for f in (32, 64, 128):
    x = conv_block(x, f)
x = layers.Flatten()(x)
x = layers.Dense(256, use_bias=False)(x)
x = layers.BatchNormalization()(x)
x = layers.ReLU()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(n_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs)

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# ---------- Train ----------
model_path = os.path.join(OUT_DIR, "emotion_cnn.keras")
callbacks = [
    keras.callbacks.ModelCheckpoint(model_path, monitor="val_accuracy",
                                    save_best_only=True),
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                  restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
]
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
          class_weight=class_weight, callbacks=callbacks)

# ---------- Evaluate on the untouched test set ----------
loss, acc = model.evaluate(test_pf)
print(f"\nTest accuracy: {acc:.3f}")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = model.predict(test_pf).argmax(axis=1)
print("\n", classification_report(y_true, y_pred, target_names=class_names))
print("Confusion matrix (rows = true, cols = predicted):")
print(confusion_matrix(y_true, y_pred))

with open(os.path.join(OUT_DIR, "labels.txt"), "w") as f:
    f.write("\n".join(class_names))
print(f"\nSaved model to {model_path}")
