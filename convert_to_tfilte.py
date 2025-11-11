import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model("recycling_model.h5", compile=False)

# Build input signature to avoid conversion errors
model.build(input_shape=(None, 32, 32, 3))

# Convert the model to TensorFlow Lite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite model
with open("recycling_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Conversion complete: recycling_model.tflite created!")
