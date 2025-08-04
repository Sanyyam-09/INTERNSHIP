import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# 1. Simulate transaction data (or load real CSV from Kaggle)
np.random.seed(42)
n_normal = 1000
n_fraud = 30

# Normal transactions
normal_data = np.random.normal(loc=0, scale=1.0, size=(n_normal, 4))

# Fraudulent transactions (different pattern)
fraud_data = np.random.normal(loc=4, scale=1.0, size=(n_fraud, 4))

# Combine data
X = np.vstack([normal_data, fraud_data])
y_true = np.array([0]*n_normal + [1]*n_fraud)  # 0 = normal, 1 = fraud

# 2. Train Isolation Forest
clf = IsolationForest(contamination=n_fraud / (n_normal + n_fraud), random_state=42)
clf.fit(X)
y_pred = clf.predict(X)

# Convert prediction labels: -1 = outlier, 1 = inlier
y_pred = np.where(y_pred == -1, 1, 0)

# 3. Evaluation
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print("\nClassification Report:")
print(classification_report(y_true, y_pred, digits=4))

# 4. Optional: Visualize
plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap="coolwarm", alpha=0.7)
plt.title("Detected Fraud (Red = Predicted Fraud)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.show()
