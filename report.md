# MNIST Handwritten Digit Recognition Project Report

## 1. Project Overview
This project builds and trains a convolutional neural network (CNN) to recognize handwritten digits from the MNIST dataset. The goal is to classify images of digits from 0 to 9 with high accuracy.

## 2. Dataset
- Dataset: MNIST
- Source: Keras built-in MNIST dataset
- Training images: 60,000
- Test images: 10,000
- Image size: 28 × 28 grayscale

## 3. Model Architecture
The model uses a small CNN with the following structure:
1. Input layer: 28 × 28 × 1 grayscale image
2. Convolutional layer: 32 filters
3. Max pooling layer
4. Convolutional layer: 64 filters
5. Max pooling layer
6. Flatten layer
7. Dense hidden layer: 128 neurons
8. Dropout layer for regularization
9. Output layer: 10 neurons for the 10 digit classes

## 4. Training Setup
- Optimizer: Adam
- Loss function: Sparse categorical crossentropy
- Metric: Accuracy
- Epochs: 3
- Validation split: 10%
- Batch size: 64

## 5. Performance
The model was trained successfully and achieved the following performance on the test set:
- Test accuracy: 99.09%
- Test loss: approximately 0.03

## 6. Notes
The model performs very well on MNIST, which is a relatively simple benchmark dataset for image classification. The high accuracy indicates that the CNN learned the visual patterns of handwritten digits effectively.

## 7. Files in the Project
- train_mnist.py: training script
- predict.py: inference script
- plot_network.py: basic topology visualization
- plot_cnn_structure.py: CNN structure visualization
- models/mnist_model.keras: trained model
