import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

os.makedirs("models", exist_ok=True)

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = x_train[..., np.newaxis]
x_test = x_test[..., np.newaxis]

model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(x_train, y_train, epochs=3, validation_split=0.1, batch_size=64)

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {accuracy:.4f}")

model.save("models/mnist_model.keras")

# Show a sample prediction
sample_index = 0
sample_image = x_test[sample_index]
sample_label = y_test[sample_index]
prediction = np.argmax(model.predict(sample_image[np.newaxis, ...], verbose=0), axis=1)[0]

plt.figure(figsize=(2, 2))
plt.imshow(sample_image[..., 0], cmap="gray")
plt.title(f"True: {sample_label} | Pred: {prediction}")
plt.axis("off")
plt.tight_layout()
plt.savefig("models/sample_prediction.png")
plt.close()

print("Model saved to models/mnist_model.keras")
print("Sample visualization saved to models/sample_prediction.png")
