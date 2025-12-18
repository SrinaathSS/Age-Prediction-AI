import os
import json
import numpy as np
import tensorflow as tf
from google.colab import drive
from sklearn.model_selection import train_test_split

print("\n--- Building `tf.data` Pipeline ---")

train_files, val_files, train_labels, val_labels = train_test_split(
    my_files, my_labels, test_size=0.2, random_state=42, stratify=my_labels
)

IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def parse_image(filename, label):
    image = tf.io.read_file(filename)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = image / 255.0
    return image, label

def augment_image(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    return image, label

def create_dataset(files, labels, is_training=True):
    dataset = tf.data.Dataset.from_tensor_slices((files, labels))
    dataset = dataset.map(parse_image, num_parallel_calls=AUTOTUNE)
    if is_training:
        dataset = dataset.shuffle(buffer_size=1000)
        dataset = dataset.map(augment_image, num_parallel_calls=AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(buffer_size=AUTOTUNE)
    return dataset

train_ds = create_dataset(train_files, train_labels)
val_ds = create_dataset(val_files, val_labels, is_training=False)
print("Training and validation datasets are ready!")

print("\n--- Defining Model Architecture and Loading Checkpoint if Available ---")

def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1)
    ])
    return model

    if os.path.exists(MODEL_SAVE_PATH):
    print(f"Checkpoint found! Loading full model from: {MODEL_SAVE_PATH}")
    model = tf.keras.models.load_model(MODEL_SAVE_PATH)
else:
    print("No checkpoint found. Building a new model from scratch.")
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='mae',
        metrics=['mae']
    )

print("\n--- Setting Up Training ---")

checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=MODEL_SAVE_PATH, monitor='val_mae', mode='min',
    save_best_only=True, save_weights_only=False, verbose=1
)
early_stopping_callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_mae', mode='min', patience=5, verbose=1, restore_best_weights=True
)
reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_mae', mode='min', factor=0.2, patience=2, verbose=1
)

NUM_EPOCHS = 40
print(f"\nStarting training for Model {TEAM_MEMBER_ID} for up to {NUM_EPOCHS} epochs...")

history = model.fit(
    train_ds,
    epochs=NUM_EPOCHS,
    validation_data=val_ds,
    callbacks=[checkpoint_callback, early_stopping_callback, reduce_lr_callback]
)

print(f"\nTraining complete! Your best model has been saved to: {MODEL_SAVE_PATH}")
