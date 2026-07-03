import os
import numpy as np
from tensorflow import keras
from PIL import Image

model_path = "models/mnist_model.keras"
image_path = "sample.png"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model not found at {model_path}. Train it first with python3 train_mnist.py")

model = keras.models.load_model(model_path)

img = Image.open(image_path).convert("L")
img = img.resize((28, 28))
arr = np.array(img, dtype="float32") / 255.0
arr = arr[..., np.newaxis]

pred = np.argmax(model.predict(arr[np.newaxis, ...], verbose=0), axis=1)[0]
print(f"Predicted digit: {pred}")
