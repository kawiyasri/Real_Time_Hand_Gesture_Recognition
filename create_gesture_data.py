
import cv2
import numpy as np
from pathlib import Path

# Project dataset location
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "gesture_dataset" / "raw"

# Available gesture classes
CLASSES = [
    "One", "Ten", "Two", "Three", "Four",
    "Five", "Six", "Seven", "Eight", "Nine"
]

# Region of Interest (ROI)
ROI_TOP = 100
ROI_BOTTOM = 300
ROI_RIGHT = 150
ROI_LEFT = 350

# Background settings
background = None
accumulated_weight = 0.5


def cal_accum_avg(frame):
    global background

    if background is None:
        background = frame.copy().astype("float")
        return

    cv2.accumulateWeighted(
        frame, background, accumulated_weight
    )


def segment_hand(frame, threshold=25):
    global background

    if background is None:
        return None

    diff = cv2.absdiff(
        background.astype("uint8"), frame
    )

    _, thresholded = cv2.threshold(
        diff, threshold, 255, cv2.THRESH_BINARY
    )

    contours, hierarchy = cv2.findContours(
        thresholded.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    hand_contour = max(contours, key=cv2.contourArea)

    # Ignore very small contours
    if cv2.contourArea(hand_contour) < 500:
        return None

    return thresholded, hand_contour


# Ask which gesture to collect
print("\nAvailable gestures:")
for gesture in CLASSES:
    print("-", gesture)

gesture = input("\nEnter the gesture name to collect: ").strip().title()

if gesture not in CLASSES:
    print("Invalid gesture name. Please run the script again.")
    raise SystemExit

# Create the selected class folder
save_dir = DATA_DIR / gesture
save_dir.mkdir(parents=True, exist_ok=True)

existing_images = list(save_dir.glob("*.jpg"))
image_count = len(existing_images)

print(f"\nSaving images to: {save_dir}")
print("Keep your hand inside the blue rectangle.")
print("Press ESC to stop collection.")

# Start webcam
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Error: Could not open webcam.")
    raise SystemExit

num_frames = 0
target_images = 300

while image_count < target_images:
    ret, frame = cam.read()

    if not ret:
        print("Could not read webcam frame.")
        break

    frame = cv2.flip(frame, 1)
    frame_copy = frame.copy()

    # Extract ROI
    roi = frame[
        ROI_TOP:ROI_BOTTOM,
        ROI_RIGHT:ROI_LEFT
    ]

    gray_frame = cv2.cvtColor(
        roi, cv2.COLOR_BGR2GRAY
    )

    gray_frame = cv2.GaussianBlur(
        gray_frame, (9, 9), 0
    )

    # First 60 frames: calculate background
    if num_frames < 60:
        cal_accum_avg(gray_frame)

        cv2.putText(
            frame_copy,
            "Keep your hand OUTSIDE the box",
            (30, 400),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame_copy,
            f"Calibrating: {num_frames}/60",
            (30, 440),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    else:
        hand = segment_hand(gray_frame)

        if hand is not None:
            thresholded, hand_contour = hand

            # Draw hand contour on the webcam frame
            hand_contour = hand_contour + np.array(
                [[ROI_RIGHT, ROI_TOP]]
            )

            cv2.drawContours(
                frame_copy,
                [hand_contour],
                -1,
                (255, 0, 0),
                2
            )

            # Save segmented hand image
            file_path = save_dir / f"{image_count:04d}.jpg"

            cv2.imwrite(
                str(file_path), thresholded
            )

            image_count += 1

            cv2.imshow(
                "Thresholded Hand Image", thresholded
            )

        else:
            cv2.putText(
                frame_copy,
                "No hand detected",
                (30, 400),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.putText(
            frame_copy,
            f"Gesture: {gesture} | Images: {image_count}/{target_images}",
            (20, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Draw ROI rectangle
    cv2.rectangle(
        frame_copy,
        (ROI_RIGHT, ROI_TOP),
        (ROI_LEFT, ROI_BOTTOM),
        (255, 128, 0),
        3
    )

    cv2.imshow("Gesture Data Collection", frame_copy)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        print("\nCollection stopped by user.")
        break

    num_frames += 1

cam.release()
cv2.destroyAllWindows()

print(f"\nCollection completed for: {gesture}")
print(f"Images saved: {image_count}")
print(f"Folder: {save_dir}")
