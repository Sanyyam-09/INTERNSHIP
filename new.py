# mnist_digit_classifier.py

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix, classification_report

# Step 1: Load Dataset
print("📥 Loading MNIST dataset...")
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Step 2: Preprocess Images
print("🧼 Preprocessing images...")
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# One-hot encode labels
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# Step 3: Build CNN Model
print("🔧 Building CNN model...")
model = Sequential([
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])

# Step 4: Compile the Model
print("⚙ Compiling model...")
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Step 5: Train the Model
print("🏋 Training model...")
model.fit(X_train, y_train_cat, validation_split=0.1, epochs=5, batch_size=128)

# Step 6: Evaluate the Model
print("🧪 Evaluating on test data...")
test_loss, test_acc = model.evaluate(X_test, y_test_cat)
print(f"✅ Test Accuracy: {test_acc:.4f}")

# Step 7: Predict and Confusion Matrix
print("🔍 Generating predictions and confusion matrix...")
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(10), yticklabels=range(10))
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# Classification Report
print("📄 Classification Report:\n")
print(classification_report(y_test, y_pred_classes))