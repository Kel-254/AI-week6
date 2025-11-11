import cv2
import numpy as np
from tensorflow.lite.python.interpreter import Interpreter

# Load the TensorFlow Lite model
interpreter = Interpreter(model_path="recycling_model.tflite")
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Labels
labels = ["Non-Recyclable", "Recyclable"]

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("Starting real-time Edge AI inference. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = cv2.resize(frame, (32, 32))
    input_data = np.expand_dims(img / 255.0, axis=0).astype(np.float32)

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]

    # Get prediction
    prediction = labels[int(output > 0.5)]

    # Display prediction on frame
    color = (0, 255, 0) if prediction == "Recyclable" else (0, 0, 255)
    cv2.putText(frame, f"{prediction}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Show the video
    cv2.imshow("Edge AI - Recycling Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
