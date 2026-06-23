import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger
)

from models.dncnn import build_dncnn
from utils.preprocessing import image_generator

print("=" * 60)
print("      AI IMAGE DENOISING SYSTEM")
print("=" * 60)

# -------------------------------------------------
# Configuration
# -------------------------------------------------

TRAIN_PATH = "dataset/train"

PATCH_SIZE = 128

BATCH_SIZE = 16

EPOCHS = 200

STEPS_PER_EPOCH = 250

LEARNING_RATE = 1e-3

# -------------------------------------------------
# Dataset Generator
# -------------------------------------------------

train_generator = image_generator(
    folder=TRAIN_PATH,
    patch_size=PATCH_SIZE,
    batch_size=BATCH_SIZE
)

output_signature = (
    tf.TensorSpec(
        shape=(None, PATCH_SIZE, PATCH_SIZE, 3),
        dtype=tf.float32
    ),
    tf.TensorSpec(
        shape=(None, PATCH_SIZE, PATCH_SIZE, 3),
        dtype=tf.float32
    )
)

train_dataset = tf.data.Dataset.from_generator(
    lambda: train_generator,
    output_signature=output_signature
)

train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

# -------------------------------------------------
# Build Model
# -------------------------------------------------

print("\nBuilding DnCNN...")

model = build_dncnn(
    image_size=PATCH_SIZE
)

model.summary()

# -------------------------------------------------
# Compile
# -------------------------------------------------

model.compile(
    optimizer=Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="mse",
    metrics=[
        "mae",
        "mse"
    ]
)

# -------------------------------------------------
# Callbacks
# -------------------------------------------------

checkpoint = ModelCheckpoint(
    filepath="dncnn_model.keras",
    monitor="loss",
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="loss",
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

csv_logger = CSVLogger(
    "logs/training_log.csv",
    append=True
)

# -------------------------------------------------
# Training
# -------------------------------------------------

print("\nTraining Started...\n")

history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    callbacks=[
        checkpoint,
        reduce_lr,
        csv_logger
    ],
    verbose=1
)

# -------------------------------------------------
# Save Final Model
# -------------------------------------------------

print("\nTraining Completed Successfully!")

model.save("dncnn_model.keras")

print("Best Model Saved.")