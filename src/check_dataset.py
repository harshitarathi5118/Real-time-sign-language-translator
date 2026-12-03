
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/sign_landmarks.csv")

print("========== DATASET VALIDATION ==========")

# 1. Dataset information
print("\nDataset shape:", df.shape)
print("Total samples:", len(df))

# 2. Check all 26 letters
print("\nLetters present:")
print(sorted(df["label"].unique()))

# 3. Check missing values
print("\nMissing values:", df.isnull().sum().sum())

# 4. Check duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# 5. Check numeric feature columns
features = df.drop(columns=["label"])
numeric_features = features.apply(pd.to_numeric, errors="coerce")

print(
    "Non-numeric or missing feature values:",
    numeric_features.isnull().sum().sum()
)

# 6. Check infinite values
print(
    "Infinite values:",
    np.isinf(numeric_features.to_numpy()).sum()
)

# 7. Sample distribution
print("\nSamples per letter:")
print(df["label"].value_counts().sort_index())

print("\n========== VALIDATION COMPLETED ==========")
