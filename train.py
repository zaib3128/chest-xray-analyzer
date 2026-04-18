import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────
TRAIN_DIR  = 'dataset/train'
TEST_DIR   = 'dataset/test'
VAL_DIR    = 'dataset/val'
IMG_SIZE   = (150, 150)
BATCH_SIZE = 32
EPOCHS     = 10

# ─────────────────────────────────────────
# DATA GENERATORS
# ─────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)
val_gen = test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# ─────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(150, 150, 3)),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen
)

# ─────────────────────────────────────────
# EVALUATE
# ─────────────────────────────────────────
loss, accuracy = model.evaluate(test_gen)
print(f"\n✅ Test Accuracy: {accuracy * 100:.2f}%")

# ─────────────────────────────────────────
# SAVE WEIGHTS ONLY (fixes all version errors)
# ─────────────────────────────────────────
import os
os.makedirs('model', exist_ok=True)
model.save_weights('model/weights.h5')
print("✅ Weights saved to model/weights.h5")

# ─────────────────────────────────────────
# PLOT & SAVE GRAPHS
# ─────────────────────────────────────────
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.legend()

plt.savefig('model/training_history.png')
print("📊 Graph saved to model/training_history.png")