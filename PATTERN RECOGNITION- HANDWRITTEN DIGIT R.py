PATTERN RECOGNITION- HANDWRITTEN DIGIT RECOGNITION SYSTEM
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from sklearn.metrics import confusion_matrix
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
# -------------------------------
# 1. Load MNIST Dataset
# -------------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()
# Normalize & reshape
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
# One-hot encoding
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)
# -------------------------------
# 2. Build CNN Model
# -------------------------------
model = Sequential([
Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
MaxPooling2D(2,2),
Conv2D(64, (3,3), activation="relu"),
MaxPooling2D(2,2),
Flatten(),
Dense(128, activation="relu"),
Dropout(0.5),
Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
# -------------------------------
# 3. Train Model
# -------------------------------
model.fit(x_train, y_train_cat, epochs=3, batch_size=128, validation_split=0.1)
# Save the model
model.save("mnist_cnn.h5")
# -------------------------------
# 4. Evaluate Model
# -------------------------------
test_loss, test_acc = model.evaluate(x_test, y_test_cat)
print(f"\nTest Accuracy: {test_acc:.4f}")
# -------------------------------
# 5. Confusion Matrix
# -------------------------------
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test_cat, axis=1)
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix — MNIST Digit Recognition")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()
# -------------------------------
# 6. Preprocess Custom Image
# -------------------------------
def preprocess_image(img_path):
# Load in grayscale
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
# Apply Gaussian blur (remove noise)
img = cv2.GaussianBlur(img, (5,5), 0)
# Thresholding (make digit white, background black)
_, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
# Find bounding box of the digit
coords = cv2.findNonZero(img)
x, y, w, h = cv2.boundingRect(coords)
digit = img[y:y+h, x:x+w]
# Resize digit to fit 20x20 box
digit = cv2.resize(digit, (20,20))
# Create a 28x28 canvas and paste digit in center
canvas = np.zeros((28,28), dtype=np.uint8)
x_offset = (28 - 20) // 2
y_offset = (28 - 20) // 2
canvas[y_offset:y_offset+20, x_offset:x_offset+20] = digit
# Normalize
canvas = canvas / 255.0
# Reshape for model
canvas = canvas.reshape(1, 28, 28, 1)
return canvas
# -------------------------------
# 7. Predict Custom Image
# -------------------------------
def predict_my_image(img_path):
model = load_model("mnist_cnn.h5")
processed_img = preprocess_image(img_path)
prediction = model.predict(processed_img)
digit = np.argmax(prediction)
plt.subplot(1,2,1)
original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
plt.imshow(original, cmap="gray")
plt.title("Original Image")
plt.axis("off")
plt.subplot(1,2,2)
plt.imshow(processed_img.reshape(28,28), cmap="gray")
plt.title(f"Processed → Predicted: {digit}")
plt.axis("off")
plt.show()
return digit
# -------------------------------
# Example Usage
# -------------------------------
print("Prediction for custom image:", predict_my_image("c:\\Users\\Administrator\\Desktop\\test.png"))