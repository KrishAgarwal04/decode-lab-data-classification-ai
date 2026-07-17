"""
=====================================================================
DecodeLabs - AI Internship - Project 2
Data Classification Using AI
=====================================================================

IPO FRAMEWORK:
INPUT   -> Load Iris dataset, understand it, scale features
PROCESS -> Train-Test split, apply KNN classification algorithm
OUTPUT  -> Confusion Matrix, Accuracy, F1 Score, Elbow curve for K

=====================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    classification_report
)

# ---------------------------------------------------------------------
# STEP 1 (INPUT): LOAD AND UNDERSTAND THE DATASET
# ---------------------------------------------------------------------

print("=" * 60)
print("STEP 1: LOADING & UNDERSTANDING THE DATASET (Iris Benchmark)")
print("=" * 60)

iris = load_iris()
X = iris.data              # Features: sepal/petal length & width
y = iris.target            # Labels: 0=Setosa, 1=Versicolor, 2=Virginica

df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = [iris.target_names[i] for i in y]

print(f"\nTotal Samples : {df.shape[0]}")
print(f"Total Features: {X.shape[1]}")
print(f"Classes       : {list(iris.target_names)}")
print("\nFirst 5 rows of dataset:\n", df.head())
print("\nClass distribution (balanced check):\n",
      df["species"].value_counts())

# ---------------------------------------------------------------------
# STEP 2 (INPUT - Gatekeeper Rule): FEATURE SCALING
# ---------------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 2: FEATURE SCALING (StandardScaler: mean=0, variance=1)")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Scaling done. Example (first row) BEFORE vs AFTER scaling:")
print("Before:", X[0])
print("After :", np.round(X_scaled[0], 2))

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,      # 20% held out for validation
    random_state=42,    # reproducible shuffle
    stratify=y          # keeps class balance equal in both sets
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples : {X_test.shape[0]}")

# ---------------------------------------------------------------------
# STEP 4 (Tuning the Engine): CHOOSING BEST K (Elbow Method)
# ---------------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 4: FINDING OPTIMAL K (Elbow Method)")
print("=" * 60)

error_rates = []
k_range = range(1, 21)

for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train, y_train)
    pred_temp = knn_temp.predict(X_test)
    error_rates.append(np.mean(pred_temp != y_test))

# NOTE: We avoid blindly picking the raw minimum-error K, because K=1
# often "wins" on error rate but is actually OVERFITTING (memorizing
# noise, as warned in the training slides). A true "elbow" pick is the
# smallest k >= 3 whose error is within a small tolerance of the best

# error seen; this favors a more generalizable, stable model.

min_error = min(error_rates)
tolerance = 0.02

candidates = [
    k for k, err in zip(k_range, error_rates)
    if err <= min_error + tolerance and k >= 3
]

best_k = candidates[0] if candidates else k_range[np.argmin(error_rates)]

print(f"Best K found at the 'elbow' (robust, avoids K=1 overfitting): K = {best_k}")

plt.figure(figsize=(8, 5))
plt.plot(k_range, error_rates, marker="o", linestyle="--", color="darkblue")
plt.axvline(best_k, color="orange", linestyle=":", label=f"Optimal K = {best_k}")
plt.title("Tuning the Engine: Error Rate vs K Value")
plt.xlabel("K Value")
plt.ylabel("Error Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("elbow_curve.png", dpi=150)

print("Saved elbow curve plot -> elbow_curve.png")

# ---------------------------------------------------------------------
# STEP 5 (PROCESS - Scikit-Learn Workflow): TRAIN FINAL MODEL
# ---------------------------------------------------------------------

print("\n" + "=" * 60)
print(f"STEP 5: TRAINING FINAL KNN MODEL (K = {best_k})")
print("=" * 60)

model = KNeighborsClassifier(n_neighbors=best_k)  # Instantiate
model.fit(X_train, y_train)                        # Train
predictions = model.predict(X_test)               # Predict

print("Model trained successfully!")

# ---------------------------------------------------------------------
# STEP 6 (OUTPUT): CONFUSION MATRIX + ACCURACY + F1 SCORE
# ---------------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 6: OUTPUT VALIDATION (Don't trust accuracy alone!)")
print("=" * 60)

acc = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="weighted")
cm = confusion_matrix(y_test, predictions)

print(f"\nAccuracy: {acc:.4f} ({acc*100:.2f}%)")
print(f"F1 Score : {f1:.4f} (weighted average)")

print("\nFull Classification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))

# Confusion Matrix Heatmap

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix: The Diagnostic Tool")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

print("\nSaved confusion matrix plot -> confusion_matrix.png")

print("\n" + "=" * 60)
print("PROJECT 2 COMPLETE - Milestone Unlocked!")
print("=" * 60)