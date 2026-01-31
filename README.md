# Face Emotion Detection

A real-time face emotion detection application using computer vision and deep learning.

## Description

This project uses OpenCV for face detection and a pre-trained TensorFlow/Keras model to recognize emotions from facial expressions in real-time video feed from a webcam. The system can detect 7 different emotions: angry, disgust, fear, happy, sad, surprise, and neutral.

## Features

- Real-time emotion detection from webcam feed
- Face detection using Haar cascades
- Emotion classification using deep learning model
- Visual feedback with emotion labels on detected faces

## Prerequisites

- Python 3.7+
- Webcam
- Pre-trained emotion detection model (`emotion_model.h5`)

## Installation

1. Clone or download this repository
2. Install the required Python packages:

```bash
pip install opencv-python tensorflow numpy
```

## Usage

1. Ensure you have the `emotion_model.h5` file in the project directory
2. Run the application:

```bash
python acp.py
```

3. A window will open showing your webcam feed with detected faces and emotion labels
4. Press 'q' to quit the application

## Files

- `acp.py`: Main application script
- `emotion_labels.py`: Contains the list of emotion labels
- `emotion_model.h5`: Pre-trained emotion detection model
- `README.md`: This file

## Model Information

The emotion detection model is a convolutional neural network trained on facial expression datasets. It expects 48x48 grayscale images as input and outputs probabilities for each of the 7 emotion classes.

## Requirements

- OpenCV
- TensorFlow/Keras
- NumPy

## License

This project is for educational purposes. Please check the licenses of the individual libraries used.