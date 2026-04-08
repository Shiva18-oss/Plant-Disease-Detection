"""
train_model.py — Train Plant Disease Detection Model
======================================================
Run this ONCE to train your model before starting the web app.

Usage:
    python train_model.py --dataset PlantVillage --epochs 20
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# ─── Config ───────────────────────────────────────────────────────────────────
IMG_SIZE    = 150
BATCH_SIZE  = 32
EPOCHS      = 20
MODEL_SAVE  = 'model/plant_disease_model.h5'
RESULTS_DIR = 'training_results'

# ─── Argument Parser ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='PlantVillage', help='Path to dataset directory')
parser.add_argument('--epochs', type=int, default=EPOCHS)
parser.add_argument('--batch', type=int, default=BATCH_SIZE)
args = parser.parse_args()

DATASET_DIR = args.dataset
EPOCHS      = args.epochs
BATCH_SIZE  = args.batch

os.makedirs('model', exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print(f"\n{'='*50}")
print("  🌿 Plant Disease Detection — Model Training")
print(f"{'='*50}")
print(f"  Dataset : {DATASET_DIR}")
print(f"  Epochs  : {EPOCHS}")
print(f"  Batch   : {BATCH_SIZE}")
print(f"  ImgSize : {IMG_SIZE}x{IMG_SIZE}")
print(f"{'='*50}\n")

# ─── Data Generators ──────────────────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

NUM_CLASSES = len(train_gen.class_indices)
CLASS_NAMES = list(train_gen.class_indices.keys())
print(f"✅ Found {NUM_CLASSES} classes")
print(f"✅ Training samples : {train_gen.samples}")
print(f"✅ Validation samples: {val_gen.samples}\n")

# Save class names
import json
with open('model/class_names.json', 'w') as f:
    json.dump(CLASS_NAMES, f, indent=2)
print("✅ Class names saved to model/class_names.json\n")

# ─── Model ────────────────────────────────────────────────────────────────────
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze base initially

model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─── Callbacks ────────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(MODEL_SAVE, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-6, verbose=1)
]

# ─── Phase 1: Train top layers ────────────────────────────────────────────────
print("\n📌 Phase 1: Training top layers (base frozen)...\n")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS // 2,
    callbacks=callbacks,
    verbose=1
)

# ─── Phase 2: Fine-tune last 30 layers ───────────────────────────────────────
print("\n📌 Phase 2: Fine-tuning (unfreezing last 30 layers)...\n")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    initial_epoch=history1.epoch[-1] + 1,
    callbacks=callbacks,
    verbose=1
)

# ─── Save final model ─────────────────────────────────────────────────────────
model.save(MODEL_SAVE)
print(f"\n✅ Model saved to {MODEL_SAVE}")

# ─── Combine histories ────────────────────────────────────────────────────────
def combine_history(h1, h2, key):
    return h1.history[key] + h2.history[key]

acc     = combine_history(history1, history2, 'accuracy')
val_acc = combine_history(history1, history2, 'val_accuracy')
loss    = combine_history(history1, history2, 'loss')
val_loss= combine_history(history1, history2, 'val_loss')
epochs_range = range(1, len(acc) + 1)

# ─── Plot Training Curves ─────────────────────────────────────────────────────
plt.figure(figsize=(14, 5))
plt.suptitle('Training Results', fontsize=14, fontweight='bold')

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, 'b-o', label='Train Accuracy', markersize=4)
plt.plot(epochs_range, val_acc, 'r-o', label='Val Accuracy', markersize=4)
plt.xlabel('Epochs'); plt.ylabel('Accuracy')
plt.title('Accuracy'); plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, 'b-o', label='Train Loss', markersize=4)
plt.plot(epochs_range, val_loss, 'r-o', label='Val Loss', markersize=4)
plt.xlabel('Epochs'); plt.ylabel('Loss')
plt.title('Loss'); plt.legend(); plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.png'), dpi=120, bbox_inches='tight')
print(f"✅ Training curves saved")

# ─── Evaluation ───────────────────────────────────────────────────────────────
print("\n📊 Evaluating on validation set...")
val_loss_score, val_acc_score = model.evaluate(val_gen, verbose=1)
print(f"\n✅ Final Val Accuracy : {val_acc_score*100:.2f}%")
print(f"✅ Final Val Loss     : {val_loss_score:.4f}")

# ─── Confusion Matrix (top 15 classes) ───────────────────────────────────────
print("\n📊 Generating confusion matrix (first 15 classes)...")
val_gen.reset()
y_pred = model.predict(val_gen, verbose=1)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = val_gen.classes

TOP = min(15, NUM_CLASSES)
mask = y_true < TOP
cm = confusion_matrix(y_true[mask], y_pred_classes[mask])
labels = [c.split('___')[-1][:15] for c in CLASS_NAMES[:TOP]]

plt.figure(figsize=(14, 10))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels,
            cmap='Greens', linewidths=0.5)
plt.title('Confusion Matrix (first 15 classes)', fontsize=13)
plt.xlabel('Predicted'); plt.ylabel('True')
plt.xticks(rotation=45, ha='right', fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'), dpi=120, bbox_inches='tight')
print(f"✅ Confusion matrix saved")

print(f"\n{'='*50}")
print("  🎉 Training Complete!")
print(f"  Model saved : {MODEL_SAVE}")
print(f"  Results     : {RESULTS_DIR}/")
print(f"{'='*50}")
print("\n  Now run: python app.py\n")
