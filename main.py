import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# -----------------------------
# 1. LOAD DATA
# -----------------------------
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("===== DATASET INFO =====")
print("Shape of X:", X.shape)
print("Target classes:", data.target_names)


# -----------------------------
# 2. DATA QUALITY CHECKS
# -----------------------------
print("\n===== DATA QUALITY CHECKS =====")
print("Missing values per column:\n", X.isnull().sum())
print("Duplicate rows:", X.duplicated().sum())
print("Class distribution:\n", y.value_counts())


# -----------------------------
# 3. TRAIN-TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n===== TRAIN-TEST SPLIT =====")
print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)


# -----------------------------
# 4. TRAIN MODEL
# -----------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


# -----------------------------
# 5. PREDICT
# -----------------------------
y_pred = model.predict(X_test)


# -----------------------------
# 6. EVALUATE PERFORMANCE
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")
cm = confusion_matrix(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
print("Confusion Matrix:\n", cm)


# -----------------------------
# 7. ROBUSTNESS TEST USING NOISE
# -----------------------------
noise = np.random.normal(0, 0.5, X_test.shape)
X_test_noisy = X_test + noise

y_pred_noisy = model.predict(X_test_noisy)

accuracy_noisy = accuracy_score(y_test, y_pred_noisy)
precision_noisy = precision_score(y_test, y_pred_noisy, average="weighted")
recall_noisy = recall_score(y_test, y_pred_noisy, average="weighted")
f1_noisy = f1_score(y_test, y_pred_noisy, average="weighted")

print("\n===== ROBUSTNESS TEST (AFTER NOISE) =====")
print("Accuracy :", accuracy_noisy)
print("Precision:", precision_noisy)
print("Recall   :", recall_noisy)
print("F1 Score :", f1_noisy)


# -----------------------------
# 8. SIMPLE RELIABILITY SUMMARY
# -----------------------------
print("\n===== RELIABILITY SUMMARY =====")
if accuracy_noisy >= accuracy - 0.10:
    print("Model is reasonably stable under noisy input.")
else:
    print("Model performance drops noticeably under noisy input.")