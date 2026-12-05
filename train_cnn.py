"""
Train, evaluate, and save a MobileNetV2 Transfer Learning CNN for vehicle classification.
Run from project root:
    python train_cnn.py
"""

import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
import tensorflow as tf
from keras import layers
from sklearn.metrics import classification_report

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

keras.utils.set_random_seed(42)

DATA_DIR = Path("data/processed/vehicle_cls")
MODEL_DIR = Path("models/cnn")
IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 15

# 1. Load train and validation splits from class folders
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR / "train", image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=42
)
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR / "val", image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False
)

class_names = list(train_ds.class_names)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
(MODEL_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# 2. Build MobileNetV2 Transfer Learning model
inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
])(inputs)
x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)

base_model = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False

x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 3. Train and save the best checkpoint
callbacks = [
    keras.callbacks.ModelCheckpoint(
        str(MODEL_DIR / "vehicle_cnn.keras"), monitor="val_accuracy", save_best_only=True
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    ),
]
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# 4. Evaluate per-class Precision, Recall, and F1-Score
y_true = np.concatenate([y.numpy() for _, y in val_ds])
y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
print("\n--- Validation Classification Report ---")
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

# 5. Save accuracy and loss curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(history.history["accuracy"], label="Train")
ax1.plot(history.history["val_accuracy"], label="Val")
ax1.set_title("Accuracy")
ax1.legend()

ax2.plot(history.history["loss"], label="Train")
ax2.plot(history.history["val_loss"], label="Val")
ax2.set_title("Loss")
ax2.legend()

plt.tight_layout()
plt.savefig(MODEL_DIR / "training_history.png", dpi=150)
print(f"Saved model and plot to: {MODEL_DIR}")