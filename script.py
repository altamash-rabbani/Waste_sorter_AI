'''
This is script in which there is a webcam model.
'''
import tensorflow as tf
import numpy as np
import cv2
import json

# Load model and labels
model = tf.keras.models.load_model("waste_sorting_model.h5")

with open("class_labels.json", "r") as f:
    class_labels = json.load(f)

# Convert to integer keys
idx_to_label = {int(k): v for k, v in class_labels.items()}

# Define which classes are recyclable
recyclable = ['plastic', 'paper', 'metal', 'glass']
non_recyclable = ['trash']

IMG_SIZE = 224
cap = cv2.VideoCapture(0)
print("✅ Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Prepare image for model
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    preds = model.predict(img)
    class_index = np.argmax(preds)
    label = idx_to_label[class_index]
    confidence = np.max(preds)

    # Determine recyclability
    if label in recyclable:
        status = "♻️ Recyclable Waste"
        color = (0, 255, 0)  # Green
    else:
        status = "🚯 Non-Recyclable Waste"
        color = (0, 0, 255)  # Red

    # Display info on frame
    cv2.putText(frame, f"{label.upper()} ({confidence*100:.1f}%)", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, status, (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("AI Waste Sorting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
