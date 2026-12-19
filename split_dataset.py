
import os
import random
import shutil

# Dataset folders
RAW_DIR = "gesture_dataset/raw"
TRAIN_DIR = "gesture_dataset/train"
TEST_DIR = "gesture_dataset/test"

# Split ratio
TRAIN_RATIO = 0.80

random.seed(42)

for gesture in os.listdir(RAW_DIR):

    source_folder = os.path.join(RAW_DIR, gesture)

    if not os.path.isdir(source_folder):
        continue

    images = [
        file for file in os.listdir(source_folder)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    split_index = int(len(images) * TRAIN_RATIO)

    train_images = images[:split_index]
    test_images = images[split_index:]

    train_folder = os.path.join(TRAIN_DIR, gesture)
    test_folder = os.path.join(TEST_DIR, gesture)

    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    # Copy training images
    for image in train_images:
        shutil.copy2(
            os.path.join(source_folder, image),
            os.path.join(train_folder, image)
        )

    # Copy testing images
    for image in test_images:
        shutil.copy2(
            os.path.join(source_folder, image),
            os.path.join(test_folder, image)
        )

    print(
        f"{gesture}: {len(train_images)} training, "
        f"{len(test_images)} testing"
    )

print("\nDataset splitting completed!")
