
import os
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Dense, Flatten, Conv2D, MaxPool2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ReduceLROnPlateau,
    ModelCheckpoint,
    EarlyStopping
)

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(BASE_DIR, "gesture_dataset", "train")
TEST_PATH = os.path.join(BASE_DIR, "gesture_dataset", "test")

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 10
EPOCHS = 10

MODEL_PATH = os.path.join(BASE_DIR, "best_model_dataflair3.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")

# Explicit alphabetical order of gesture folders
CLASS_NAMES = [
    "Eight", "Five", "Four", "Nine", "One",
    "Seven", "Six", "Ten", "Three", "Two"
]

print("TensorFlow version:", tf.__version__)
print("Training folder:", TRAIN_PATH)
print("Testing folder:", TEST_PATH)

# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    class_names=CLASS_NAMES,
    shuffle=True,
    seed=42
)

# ==========================================
# 3. LOAD TESTING DATA
# ==========================================

test_ds = keras.utils.image_dataset_from_directory(
    TEST_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    class_names=CLASS_NAMES,
    shuffle=False
)

print("\nClass mapping:")
for index, name in enumerate(CLASS_NAMES):
    print(index, ":", name)

# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

def preprocess_images(images, labels):
    images = tf.keras.applications.vgg16.preprocess_input(images)
    return images, labels

train_ds = train_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

test_ds = test_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

# ==========================================
# 5. BUILD CNN MODEL
# ==========================================

model = Sequential()

model.add(Input(shape=(64, 64, 3)))

model.add(Conv2D(
    filters=32,
    kernel_size=(3, 3),
    activation="relu"
))
model.add(MaxPool2D(pool_size=(2, 2), strides=2))

model.add(Conv2D(
    filters=64,
    kernel_size=(3, 3),
    activation="relu",
    padding="same"
))
model.add(MaxPool2D(pool_size=(2, 2), strides=2))

model.add(Conv2D(
    filters=128,
    kernel_size=(3, 3),
    activation="relu",
    padding="valid"
))
model.add(MaxPool2D(pool_size=(2, 2), strides=2))

model.add(Flatten())

model.add(Dense(64, activation="relu"))
model.add(Dense(128, activation="relu"))
model.add(Dense(128, activation="relu"))

model.add(Dense(10, activation="softmax"))

# ==========================================
# 6. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 7. CALLBACKS
# ==========================================

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=1,
    min_lr=0.0001,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\nStarting CNN training...\n")

history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=test_ds,
    callbacks=[reduce_lr, early_stop, checkpoint]
)

# ==========================================
# 9. LOAD BEST MODEL
# ==========================================

model = keras.models.load_model(MODEL_PATH)

# ==========================================
# 10. EVALUATE MODEL
# ==========================================

print("\nEvaluating model on all test images...")

test_loss, test_accuracy = model.evaluate(test_ds)

print("\nFinal Test Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# ==========================================
# 11. SAVE CLASS NAMES
# ==========================================

with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(CLASS_NAMES, file)

print("\nClass names saved successfully.")

# ==========================================
# 12. DISPLAY SAMPLE PREDICTIONS
# ==========================================

print("\nSample predictions:")

for images, labels in test_ds.take(1):

    predictions = model.predict(images, verbose=0)

    for index in range(len(predictions)):

        predicted_class = CLASS_NAMES[
            predictions[index].argmax()
        ]

        actual_class = CLASS_NAMES[
            labels[index].numpy().argmax()
        ]

        print(
            f"Actual: {actual_class:8s} | "
            f"Predicted: {predicted_class}"
        )

print("\n================================")
print("CNN TRAINING COMPLETED!")
print("================================")
print("Model saved at:", MODEL_PATH)
print("Class names saved at:", CLASS_NAMES_PATH)
