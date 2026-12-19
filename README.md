# Real-Time Hand Gesture Recognition

A deep learning-based desktop application that recognises hand gestures in real time using a webcam. Built with Python, TensorFlow, OpenCV and PySide6, the project combines a custom Convolutional Neural Network (CNN) with computer vision techniques and an interactive desktop interface.

## Project Overview

This project aims to identify and classify hand gestures from live webcam input. It uses background subtraction and image preprocessing to isolate hand movements within a predefined Region of Interest (ROI), then passes the processed image to a trained CNN model for classification.

The application provides real-time gesture predictions, confidence scores, hand bounding boxes and prediction history through a custom desktop interface.

## Key Features

- **Real-Time Gesture Recognition:** Classifies hand gestures using a webcam.
- **Custom CNN Model:** Deep learning model trained to recognise 10 gesture classes.
- **Hand Detection:** Background subtraction and contour detection to identify foreground hand regions.
- **Region of Interest (ROI):** Focuses detection on a designated camera area.
- **Bounding Box Visualisation:** Displays a green bounding box around the detected foreground region.
- **Prediction Smoothing:** Uses confidence filtering and a rolling prediction window to reduce flickering.
- **Confidence Monitoring:** Displays prediction confidence in percentage format.
- **Interactive Desktop Interface:** Custom-designed GUI developed using PySide6.
- **Session History:** Displays recently recognised gestures.
- **Camera Controls:** Start, stop and reset functionality.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development and inference |
| OpenCV | Webcam processing and hand segmentation |
| NumPy | Image processing and numerical operations |
| PySide6 | Desktop graphical user interface |
| Matplotlib | Training visualisation and analysis |

## Supported Gestures

The model is trained to recognise the following 10 classes:

1. Eight
2. Five
3. Four
4. Nine
5. One
6. Seven
7. Six
8. Ten
9. Three
10. Two

## Project Structure

```text
real-time-hand-gesture-recognition/
│
├── gesture_app.py
├── trainCNN.py
├── model_for_gesture.py
├── create_gesture_data.py
├── split_dataset.py
│
├── best_model_dataflair3.keras
├── class_names.json
│
├── gesture_dataset/
│   ├── raw/
│   ├── train/
│   └── test/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Model Development

The project follows a supervised learning approach.

### 1. Dataset Collection
Gesture images are collected and organised into separate folders according to their corresponding gesture labels.

### 2. Dataset Preparation
The dataset is divided into training and testing subsets.

### 3. Image Preprocessing
Images are resized to 64 × 64 pixels, converted into RGB format and processed using VGG16 preprocessing.

### 4. CNN Training
A custom Convolutional Neural Network is trained to classify the ten gesture categories.

### 5. Model Evaluation
The model is evaluated using a separate test dataset, with accuracy and loss monitored during training.

### 6. Real-Time Prediction
The trained model is loaded into the desktop application to classify webcam frames after hand segmentation.

## Installation and Setup

### Prerequisites

- Python 3.12
- Webcam
- Visual Studio Code or another Python IDE

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/real-time-hand-gesture-recognition.git
```

```bash
cd real-time-hand-gesture-recognition
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python gesture_app.py
```

The desktop application will open. Click **START SESSION** to activate the webcam.

Keep the ROI empty during background calibration. Once calibration finishes, position your hand inside the orange detection region.

## Model Training

To train the CNN model using your prepared dataset:

```bash
python trainCNN.py
```

The trained model and class-name mapping are saved as:

- `best_model_dataflair3.keras`
- `class_names.json`

Place these files in the project root before launching the desktop application.

## Application Workflow

```text
Webcam Input
     |
     v
Region of Interest Selection
     |
     v
Background Subtraction
     |
     v
Contour Detection
     |
     v
Image Resizing and Preprocessing
     |
     v
Trained CNN Model
     |
     v
Gesture Classification
     |
     v
Confidence Filtering and Smoothing
     |
     v
PySide6 Desktop Interface
```

## Current Limitations

- Background subtraction can be affected by changing lighting conditions and shadows.
- The detection region is currently fixed.
- The largest foreground contour is treated as the hand candidate and is not independently verified as a hand.
- Prediction performance may vary with camera quality, hand positioning and background conditions.
- Model accuracy should be validated using independently collected webcam sessions to avoid overly optimistic evaluation results.

## Future Improvements

- Implement more robust hand detection using MediaPipe.
- Introduce data augmentation to improve model generalisation.
- Improve prediction stability under different lighting conditions.
- Support dynamic ROI positioning.
- Add more gesture categories.
- Introduce gesture-based system controls.
- Add performance metrics and session analytics.
- Improve model evaluation using independently collected datasets.

## Learning Outcomes

This project demonstrates practical implementation of:

- Convolutional Neural Networks.
- Image preprocessing and classification.
- Real-time computer vision.
- Background subtraction and contour detection.
- Model inference using TensorFlow and Keras.
- GUI development using PySide6.
- Integration of deep learning models into desktop applications.

## Author

**Kawiya Sri**

GitHub: [github.com/kawiyasri](https://github.com/kawiyasri)

---

*Developed as a hands-on computer vision and deep learning project.*
