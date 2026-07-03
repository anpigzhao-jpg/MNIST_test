# MNIST Handwritten Digit Recognition

This project trains a convolutional neural network (CNN) to recognize handwritten digits from the MNIST dataset.

## Overview
The model learns to classify grayscale images of handwritten digits from 0 to 9. It uses a compact CNN architecture that is well-suited for image recognition tasks.

## Features
- Trains a CNN on the MNIST dataset
- Saves the trained model to disk
- Generates a sample prediction visualization
- Includes a simple prediction script for new images

## Requirements
Make sure you have Python 3.9+ installed.

Install the required packages:

```bash
cd /Users/anpig/Documents/MNIST
python3 -m pip install -r requirements.txt
```

## Training the Model
Run the training script:

```bash
python3 train_mnist.py
```

This will:
- download the MNIST dataset
- train the model
- save the trained model as models/mnist_model.keras
- create a sample prediction image at models/sample_prediction.png

## Making Predictions
Place an image named sample.png in the project folder and run:

```bash
python3 predict.py
```

The script will load the trained model and print the predicted digit.

## GUI Digit Classifier
Draw a digit by hand and get a live prediction, with a preview of exactly what gets fed to the model:

```bash
python3 gui_app.py
```

![GUI screenshot](models/gui_screenshot.png)

## Model Performance
The trained model achieved approximately 99.09% accuracy on the MNIST test set.

## Project Files
- train_mnist.py — training script
- predict.py — prediction script
- gui_app.py — interactive drawing GUI for live predictions
- requirements.txt — Python dependencies
- report.md — project summary report
- models/ — saved model and figures
