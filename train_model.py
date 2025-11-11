import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# Load CIFAR-10 dataset (simulate recyclable vs non-recyclable)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Binary classification: 1=automobile, 9=truck => Recyclable
recyclable_classes = [1, 9]
train_mask = np.isin(y_train, recyclable_classes).flatten()
test_mask = np.isin(y_test, recyclable_classes).flatten()

x_train, y_train = x_train[train_mask], y_train[train_mask]
x_test, y_test = x_test[test_mask], y_test[test_mask]
y_train = (y_train == 9).astype(int)  # 1 = Recyclable, 0 = Non-recyclable
y_test = (y_test == 9).astype(int)

# Normalize pixel values
x_train, x_test = x_train / 255.0, x_test / 255.0

# Build lightweight CNN
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Compile model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train model
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), batch_size=64)

# Save trained model
model.save("recycling_model.h5")
print("✅ Model training complete and saved as recycling_model.h5")
