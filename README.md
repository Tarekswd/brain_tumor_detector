# Deep Learning Tumor Detection

This project provides a Deep Learning model and a Flask web application to detect brain tumors from MRI scans.

## Project Structure
- `MainTrain.py`: Script to train the convolutional neural network using the dataset.
- `MainTest.py`: Script for testing the model.
- `app.py`: Flask application that exposes a web interface for uploading images and getting predictions.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the application:
   ```bash
   python app.py
   ```

## Usage
Navigate to `http://127.0.0.1:5000/` in your browser. Upload an MRI scan image to check if a brain tumor is detected.
