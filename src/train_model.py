
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# File paths
DATASET_PATH = "dataset/sign_landmarks.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

print("========== MODEL TRAINING STARTED ==========")

# Load dataset
df = pd.read_csv(DATASET_PATH)

# Separate features and labels
X = df.drop("label", axis=1)
y = df["label"]

print("Dataset loaded:", df.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Initialize Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train model
print("\nTraining model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
model_path = os.path.join(MODEL_DIR, "isl_random_forest.pkl")

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)

print("\n========== TRAINING COMPLETED ==========")
