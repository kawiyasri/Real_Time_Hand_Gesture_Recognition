
import os
import json
import cv2
import numpy as np
import tensorflow as tf
from collections import deque, Counter

# --------------------------------------------------
# 1. LOAD TRAINED MODEL AND CLASS NAMES
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best_model_dataflair3.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = json.load(file)

# --------------------------------------------------
# 2. CAMERA AND ROI SETTINGS
# --------------------------------------------------

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    raise RuntimeError("Could not open webcam. Check your camera connection.")

ROI_top = 100
ROI_bottom = 300
ROI_right = 150
ROI_left = 350

background = None
accumulated_weight = 0.5
num_frames = 0

# --------------------------------------------------
# 3. PREDICTION STABILISATION SETTINGS
# --------------------------------------------------

CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_WINDOW = 10
MIN_VOTES = 6

prediction_history = deque(maxlen=SMOOTHING_WINDOW)

stable_prediction = "Waiting..."
stable_confidence = 0.0

# --------------------------------------------------
# 4. BACKGROUND CALIBRATION
# --------------------------------------------------

def cal_accum_avg(frame):
    global background

    if background is None:
        background = frame.copy().astype("float")
    else:
        cv2.accumulateWeighted(
            frame,
            background,
            accumulated_weight
        )


# --------------------------------------------------
# 5. HAND SEGMENTATION
# --------------------------------------------------

def segment_hand(frame, threshold=25):

    if background is None:
        return None

    diff = cv2.absdiff(
        background.astype("uint8"),
        frame
    )

    _, thresholded = cv2.threshold(
        diff,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    contours, hierarchy = cv2.findContours(
        thresholded.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    # Ignore very small contours
    if cv2.contourArea(largest_contour) < 500:
        return None

    return thresholded, largest_contour


# --------------------------------------------------
# 6. WEBCAM LOOP
# --------------------------------------------------

while True:

    ret, frame = cam.read()

    if not ret:
        print("Unable to read webcam frame.")
        break

    frame = cv2.flip(frame, 1)
    frame_copy = frame.copy()

    roi = frame[
        ROI_top:ROI_bottom,
        ROI_right:ROI_left
    ]

    gray_frame = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    gray_frame = cv2.GaussianBlur(
        gray_frame,
        (9, 9),
        0
    )

    # ----------------------------------------------
    # Background calibration
    # ----------------------------------------------

    if num_frames < 70:

        cal_accum_avg(gray_frame)

        cv2.putText(
            frame_copy,
            "CALIBRATING BACKGROUND - KEEP ROI EMPTY",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    else:

        hand = segment_hand(gray_frame)

        if hand is not None:

            thresholded, hand_contour = hand

            # Draw ROI and detected hand contour
            offset = np.array([ROI_right, ROI_top])
            shifted_contour = hand_contour + offset

            cv2.drawContours(
                frame_copy,
                [shifted_contour],
                -1,
                (255, 0, 0),
                2
            )

            # --------------------------------------
            # Prepare image for model prediction
            # --------------------------------------

            resized = cv2.resize(
                thresholded,
                (64, 64)
            )

            rgb_image = cv2.cvtColor(
                resized,
                cv2.COLOR_GRAY2RGB
            )

            image_array = np.expand_dims(
                rgb_image.astype("float32"),
                axis=0
            )

            image_array = tf.keras.applications.vgg16.preprocess_input(
                image_array
            )

            # --------------------------------------
            # Model prediction
            # --------------------------------------

            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            predicted_index = int(np.argmax(predictions))
            confidence = float(predictions[predicted_index])

            # Only accept sufficiently confident predictions
            if confidence >= CONFIDENCE_THRESHOLD:

                prediction_history.append(predicted_index)

                counts = Counter(prediction_history)
                most_common_index, votes = counts.most_common(1)[0]

                # Update display only when enough frames agree
                if votes >= MIN_VOTES:

                    stable_prediction = class_names[most_common_index]

                    matching_confidences = [
                        confidence
                        for index in prediction_history
                        if index == most_common_index
                    ]

                    stable_confidence = (
                        sum(matching_confidences)
                        / len(matching_confidences)
                    )

            else:
                cv2.putText(
                    frame_copy,
                    "LOW CONFIDENCE - HOLD YOUR HAND STEADY",
                    (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    2
                )

            # --------------------------------------
            # Display stable prediction
            # --------------------------------------

            cv2.putText(
                frame_copy,
                "Gesture: " + stable_prediction,
                (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame_copy,
                "Confidence: {:.1f}%".format(
                    stable_confidence * 100
                ),
                (10, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        else:
            cv2.putText(
                frame_copy,
                "No hand detected - place hand inside ROI",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2
            )

    # ----------------------------------------------
    # Draw interface elements
    # ----------------------------------------------

    cv2.rectangle(
        frame_copy,
        (ROI_right, ROI_top),
        (ROI_left, ROI_bottom),
        (255, 128, 0),
        2
    )

    cv2.putText(
        frame_copy,
        "HAND GESTURE RECOGNITION",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (51, 255, 51),
        2
    )

    cv2.imshow("Gesture Recognition", frame_copy)

    if num_frames >= 70 and hand is not None:
        cv2.imshow("Thresholded Hand", thresholded)

    num_frames += 1

    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC key
        break

cam.release()
cv2.destroyAllWindows()

