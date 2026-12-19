
import sys
import os
import json
import cv2
import numpy as np
import tensorflow as tf

from collections import deque, Counter

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QProgressBar,
    QSizePolicy
)

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap


# =========================================================
# GESTURE / 01 - HAND GESTURE RECOGNITION APPLICATION
# =========================================================

class GestureApp(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "GESTURE / 01 - Recognition Workstation"
        )

        self.resize(1150, 760)
        self.setMinimumSize(900, 650)

        # -------------------------------------------------
        # MODEL CONFIGURATION
        # -------------------------------------------------

        self.BASE_DIR = os.path.dirname(
            os.path.abspath(__file__)
        )

        self.MODEL_PATH = os.path.join(
            self.BASE_DIR,
            "best_model_dataflair3.keras"
        )

        self.CLASS_NAMES_PATH = os.path.join(
            self.BASE_DIR,
            "class_names.json"
        )

        if not os.path.exists(self.MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {self.MODEL_PATH}"
            )

        if not os.path.exists(self.CLASS_NAMES_PATH):
            raise FileNotFoundError(
                f"Class names file not found: "
                f"{self.CLASS_NAMES_PATH}"
            )

        print("Loading gesture recognition model...")

        self.model = tf.keras.models.load_model(
            self.MODEL_PATH
        )

        with open(
            self.CLASS_NAMES_PATH, "r"
        ) as file:
            self.class_names = json.load(file)

        print("Model loaded successfully!")
        print("Classes:", self.class_names)

        # -------------------------------------------------
        # CAMERA CONFIGURATION
        # -------------------------------------------------

        self.camera = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_camera)

        self.background = None
        self.num_frames = 0

        # -------------------------------------------------
        # REGION OF INTEREST
        # -------------------------------------------------

        self.ROI_top = 100
        self.ROI_bottom = 300
        self.ROI_right = 150
        self.ROI_left = 350

        # -------------------------------------------------
        # PREDICTION SETTINGS
        # -------------------------------------------------

        self.confidence_threshold = 0.75
        self.minimum_votes = 6

        self.prediction_history = deque(
            maxlen=10
        )

        self.stable_prediction = "WAITING"
        self.stable_confidence = 0.0

        self.last_history_gesture = None

        # -------------------------------------------------
        # BUILD APPLICATION
        # -------------------------------------------------

        self.setStyleSheet("""
            QMainWindow {
                background-color: #E9E6DD;
            }

            QWidget {
                color: #202723;
                font-family: 'Segoe UI';
            }

            QFrame#panel {
                background-color: #F8F6EF;
                border: 1px solid #D6D2C7;
                border-radius: 8px;
            }

            QFrame#cameraPanel {
                background-color: #202723;
                border-radius: 8px;
            }

            QLabel#mainTitle {
                font-size: 28px;
                font-weight: 800;
            }

            QLabel#subtitle {
                color: #68716A;
                font-size: 10px;
                letter-spacing: 2px;
            }

            QLabel#sectionTitle {
                font-size: 11px;
                font-weight: 700;
                color: #68716A;
            }

            QLabel#cameraText {
                color: #D6DDC7;
                font-size: 18px;
                font-weight: 600;
            }

            QLabel#gestureText {
                font-size: 42px;
                font-weight: 800;
                color: #202723;
            }

            QLabel#confidenceText {
                font-size: 28px;
                font-weight: 700;
                color: #B65F3D;
            }

            QPushButton {
                background-color: #202723;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 13px 20px;
                font-size: 11px;
                font-weight: 700;
            }

            QPushButton:hover {
                background-color: #39473E;
            }

            QPushButton:disabled {
                background-color: #B9B7AE;
                color: #77776F;
            }

            QPushButton#startButton {
                background-color: #B65F3D;
            }

            QPushButton#startButton:hover {
                background-color: #974B30;
            }

            QProgressBar {
                background-color: #DCD9CF;
                border: none;
                border-radius: 3px;
                height: 7px;
            }

            QProgressBar::chunk {
                background-color: #B65F3D;
                border-radius: 3px;
            }
        """)

        self.build_ui()

    # =====================================================
    # BUILD USER INTERFACE
    # =====================================================

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        main_layout.setContentsMargins(
            32, 25, 32, 25
        )

        main_layout.setSpacing(20)

        # -------------------------------------------------
        # HEADER
        # -------------------------------------------------

        header = QHBoxLayout()

        title_layout = QVBoxLayout()

        title = QLabel("GESTURE / 01")
        title.setObjectName("mainTitle")

        subtitle = QLabel(
            "COMPUTER VISION WORKSTATION / LIVE SESSION"
        )

        subtitle.setObjectName("subtitle")

        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)

        header.addLayout(title_layout)
        header.addStretch()

        self.status_label = QLabel(
            "● SYSTEM READY"
        )

        self.status_label.setStyleSheet(
            "color: #54744F; "
            "font-size: 11px; "
            "font-weight: bold;"
        )

        header.addWidget(self.status_label)

        main_layout.addLayout(header)

        # -------------------------------------------------
        # MAIN CONTENT
        # -------------------------------------------------

        content = QHBoxLayout()
        content.setSpacing(16)

        # CAMERA PANEL

        camera_panel = QFrame()
        camera_panel.setObjectName("cameraPanel")

        camera_layout = QVBoxLayout(camera_panel)

        camera_layout.setContentsMargins(
            18, 18, 18, 18
        )

        camera_heading = QLabel(
            "01 / LIVE CAPTURE"
        )

        camera_heading.setStyleSheet(
            "color: #D6DDC7; "
            "font-size: 11px; "
            "font-weight: bold;"
        )

        camera_layout.addWidget(camera_heading)

        self.camera_screen = QLabel(
            "CAMERA OFFLINE"
        )

        self.camera_screen.setObjectName(
            "cameraText"
        )

        self.camera_screen.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.camera_screen.setMinimumSize(
            450, 360
        )

        self.camera_screen.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        self.camera_screen.setStyleSheet("""
            background-color: #343D37;
            border: 1px solid #657064;
            border-radius: 5px;
        """)

        camera_layout.addWidget(
            self.camera_screen, 1
        )

        self.camera_footer = QLabel(
            "CAM 01 / AWAITING CONNECTION"
        )

        self.camera_footer.setStyleSheet(
            "color: #A8C18E; font-size: 10px;"
        )

        camera_layout.addWidget(
            self.camera_footer
        )

        content.addWidget(camera_panel, 3)

        # -------------------------------------------------
        # RIGHT SIDE
        # -------------------------------------------------

        right_layout = QVBoxLayout()
        right_layout.setSpacing(16)

        # PREDICTION PANEL

        prediction_panel = QFrame()
        prediction_panel.setObjectName("panel")

        prediction_layout = QVBoxLayout(
            prediction_panel
        )

        prediction_layout.setContentsMargins(
            22, 22, 22, 22
        )

        prediction_heading = QLabel(
            "02 / RECOGNISED GESTURE"
        )

        prediction_heading.setObjectName(
            "sectionTitle"
        )

        self.gesture_label = QLabel(
            "WAITING"
        )

        self.gesture_label.setObjectName(
            "gestureText"
        )

        confidence_heading = QLabel(
            "CONFIDENCE LEVEL"
        )

        confidence_heading.setObjectName(
            "sectionTitle"
        )

        self.confidence_label = QLabel(
            "0.0%"
        )

        self.confidence_label.setObjectName(
            "confidenceText"
        )

        self.confidence_bar = QProgressBar()

        self.confidence_bar.setRange(
            0, 100
        )

        self.confidence_bar.setValue(0)
        self.confidence_bar.setTextVisible(False)

        prediction_layout.addWidget(
            prediction_heading
        )

        prediction_layout.addSpacing(12)

        prediction_layout.addWidget(
            self.gesture_label
        )

        prediction_layout.addSpacing(10)

        prediction_layout.addWidget(
            confidence_heading
        )

        prediction_layout.addWidget(
            self.confidence_label
        )

        prediction_layout.addWidget(
            self.confidence_bar
        )

        right_layout.addWidget(
            prediction_panel, 2
        )

        # HISTORY PANEL

        history_panel = QFrame()
        history_panel.setObjectName("panel")

        history_layout = QVBoxLayout(
            history_panel
        )

        history_layout.setContentsMargins(
            22, 18, 22, 18
        )

        history_heading = QLabel(
            "03 / SESSION HISTORY"
        )

        history_heading.setObjectName(
            "sectionTitle"
        )

        history_layout.addWidget(
            history_heading
        )

        self.history_labels = []

        for number in range(1, 4):

            item = QLabel(
                f"0{number} / NO DATA"
            )

            item.setStyleSheet(
                "font-size: 12px; padding: 9px 0px;"
            )

            history_layout.addWidget(item)

            self.history_labels.append(item)

        right_layout.addWidget(
            history_panel, 1
        )

        content.addLayout(
            right_layout, 2
        )

        main_layout.addLayout(
            content, 1
        )

        # -------------------------------------------------
        # CONTROLS
        # -------------------------------------------------

        controls = QHBoxLayout()

        self.start_button = QPushButton(
            "START SESSION"
        )

        self.start_button.setObjectName(
            "startButton"
        )

        self.stop_button = QPushButton(
            "STOP SESSION"
        )

        self.reset_button = QPushButton(
            "RESET"
        )

        self.stop_button.setEnabled(False)

        self.start_button.clicked.connect(
            self.start_camera
        )

        self.stop_button.clicked.connect(
            self.stop_camera
        )

        self.reset_button.clicked.connect(
            self.reset_camera
        )

        controls.addWidget(
            self.start_button
        )

        controls.addWidget(
            self.stop_button
        )

        controls.addStretch()

        controls.addWidget(
            self.reset_button
        )

        main_layout.addLayout(controls)

        # FOOTER

        footer = QLabel(
            "GESTURE RECOGNITION SYSTEM"
            "                         BUILD 02.0"
        )

        footer.setStyleSheet(
            "color: #68716A; font-size: 9px;"
        )

        main_layout.addWidget(footer)

    # =====================================================
    # START CAMERA
    # =====================================================

    def start_camera(self):

        if self.camera is not None:
            return

        self.camera = cv2.VideoCapture(
            0, cv2.CAP_DSHOW
        )

        if not self.camera.isOpened():

            self.camera.release()
            self.camera = None

            self.status_label.setText(
                "● CAMERA ERROR"
            )

            self.camera_screen.setText(
                "CAMERA NOT AVAILABLE"
            )

            self.camera_footer.setText(
                "Check webcam connection and permissions"
            )

            return

        # Reset background calibration

        self.background = None
        self.num_frames = 0

        self.prediction_history.clear()

        self.stable_prediction = "WAITING"
        self.stable_confidence = 0.0
        self.last_history_gesture = None

        self.gesture_label.setText(
            "WAITING"
        )

        self.confidence_label.setText(
            "0.0%"
        )

        self.confidence_bar.setValue(0)

        self.status_label.setText(
            "● CALIBRATING"
        )

        self.camera_footer.setText(
            "CAM 01 / CONNECTED"
        )

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        self.timer.start(30)

    # =====================================================
    # UPDATE CAMERA AND PREDICT GESTURE
    # =====================================================

    def update_camera(self):

        if self.camera is None:
            return

        ret, frame = self.camera.read()

        if not ret:

            self.status_label.setText(
                "● FRAME ERROR"
            )

            self.stop_camera()
            return

        frame = cv2.flip(frame, 1)

        display_frame = frame.copy()

        # ---------------------------------------------
        # EXTRACT REGION OF INTEREST
        # ---------------------------------------------

        roi = frame[
            self.ROI_top:self.ROI_bottom,
            self.ROI_right:self.ROI_left
        ]

        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (9, 9),
            0
        )

        # ---------------------------------------------
        # DRAW ORANGE ROI BOX
        # ---------------------------------------------

        cv2.rectangle(
            display_frame,
            (self.ROI_right, self.ROI_top),
            (self.ROI_left, self.ROI_bottom),
            (0, 165, 255),
            2
        )

        cv2.putText(
            display_frame,
            "PLACE HAND HERE",
            (self.ROI_right, self.ROI_top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            2
        )

        # ---------------------------------------------
        # BACKGROUND CALIBRATION
        # ---------------------------------------------

        if self.num_frames < 70:

            if self.background is None:

                self.background = (
                    gray.copy().astype("float")
                )

            else:

                cv2.accumulateWeighted(
                    gray,
                    self.background,
                    0.5
                )

            remaining = 70 - self.num_frames

            cv2.putText(
                display_frame,
                f"CALIBRATING... {remaining}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

            self.status_label.setText(
                "● CALIBRATING"
            )

        # ---------------------------------------------
        # HAND DETECTION
        # ---------------------------------------------

        else:

            self.status_label.setText(
                "● DETECTION ACTIVE"
            )

            difference = cv2.absdiff(
                self.background.astype("uint8"),
                gray
            )

            _, thresholded = cv2.threshold(
                difference,
                25,
                255,
                cv2.THRESH_BINARY
            )

            contours, _ = cv2.findContours(
                thresholded.copy(),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            valid_contours = [
                contour
                for contour in contours
                if cv2.contourArea(contour) >= 500
            ]

            if valid_contours:

                hand_contour = max(
                    valid_contours,
                    key=cv2.contourArea
                )

                # -------------------------------------
                # GREEN HAND BOUNDING BOX
                # -------------------------------------

                x, y, w, h = cv2.boundingRect(
                    hand_contour
                )

                x += self.ROI_right
                y += self.ROI_top

                cv2.rectangle(
                    display_frame,
                    (x, y),
                    (x + w, y + h),
                    (60, 200, 100),
                    2
                )

                cv2.putText(
                    display_frame,
                    "HAND DETECTED",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (60, 200, 100),
                    2
                )

                # -------------------------------------
                # PREPARE IMAGE FOR MODEL
                # -------------------------------------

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

                image_array = (
                    tf.keras.applications.vgg16
                    .preprocess_input(image_array)
                )

                # -------------------------------------
                # MODEL PREDICTION
                # -------------------------------------

                predictions = self.model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(predictions)
                )

                confidence = float(
                    predictions[predicted_index]
                )

                if confidence >= self.confidence_threshold:

                    self.prediction_history.append(
                        (predicted_index, confidence)
                    )

                    counts = Counter(
                        index
                        for index, score
                        in self.prediction_history
                    )

                    most_common_index, votes = (
                        counts.most_common(1)[0]
                    )

                    if votes >= self.minimum_votes:

                        self.stable_prediction = (
                            self.class_names[
                                most_common_index
                            ]
                        )

                        matching_scores = [
                            score
                            for index, score
                            in self.prediction_history
                            if index == most_common_index
                        ]

                        self.stable_confidence = (
                            sum(matching_scores)
                            / len(matching_scores)
                        )

                        if (
                            self.stable_prediction
                            != self.last_history_gesture
                        ):

                            self.last_history_gesture = (
                                self.stable_prediction
                            )

                            self.add_history(
                                self.stable_prediction,
                                self.stable_confidence
                            )

                else:

                    cv2.putText(
                        display_frame,
                        "LOW CONFIDENCE",
                        (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2
                    )

                # -------------------------------------
                # UPDATE PREDICTION PANEL
                # -------------------------------------

                self.gesture_label.setText(
                    self.stable_prediction
                )

                percentage = int(
                    self.stable_confidence * 100
                )

                self.confidence_label.setText(
                    f"{self.stable_confidence * 100:.1f}%"
                )

                self.confidence_bar.setValue(
                    min(100, max(0, percentage))
                )

            else:

                cv2.putText(
                    display_frame,
                    "PLACE HAND INSIDE THE BOX",
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2
                )

                self.status_label.setText(
                    "● SEARCHING FOR HAND"
                )

        # ---------------------------------------------
        # DISPLAY CAMERA FRAME IN PYSide6
        # ---------------------------------------------

        self.num_frames += 1

        rgb_frame = cv2.cvtColor(
            display_frame,
            cv2.COLOR_BGR2RGB
        )

        height, width, channels = rgb_frame.shape

        image = QImage(
            rgb_frame.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(image)

        self.camera_screen.setPixmap(
            pixmap.scaled(
                self.camera_screen.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

    # =====================================================
    # UPDATE GESTURE HISTORY
    # =====================================================

    def add_history(self, gesture, confidence):

        new_item = (
            f"{gesture.upper()} / "
            f"{confidence * 100:.1f}%"
        )

        for index in range(2, 0, -1):

            self.history_labels[index].setText(
                self.history_labels[index - 1].text()
            )

        self.history_labels[0].setText(
            "01 / " + new_item
        )

    # =====================================================
    # STOP CAMERA
    # =====================================================

    def stop_camera(self):

        self.timer.stop()

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        self.camera_screen.clear()

        self.camera_screen.setText(
            "CAMERA OFFLINE"
        )

        self.camera_footer.setText(
            "CAM 01 / AWAITING CONNECTION"
        )

        self.status_label.setText(
            "● SYSTEM READY"
        )

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    # =====================================================
    # RESET SESSION
    # =====================================================

    def reset_camera(self):

        self.stop_camera()

        self.gesture_label.setText(
            "WAITING"
        )

        self.confidence_label.setText(
            "0.0%"
        )

        self.confidence_bar.setValue(0)

        self.prediction_history.clear()

        self.stable_prediction = "WAITING"
        self.stable_confidence = 0.0
        self.last_history_gesture = None

        for number, label in enumerate(
            self.history_labels,
            start=1
        ):

            label.setText(
                f"0{number} / NO DATA"
            )

        self.start_camera()

    # =====================================================
    # CLOSE APPLICATION
    # =====================================================

    def closeEvent(self, event):

        self.stop_camera()
        event.accept()


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = GestureApp()
    window.show()

    sys.exit(app.exec())

