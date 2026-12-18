import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

os.makedirs("models", exist_ok=True)

# Load data
df = pd.read_csv("data/credit_card_data.csv")

X = df.drop("approved", axis=1)
y = df["approved"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)

print("✅ Model trained successfully!")
print(f"\nAccuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance
print("\nFeature Importance:")
for feat, imp in sorted(
    zip(X.columns, model.feature_importances_),
    key=lambda x: -x[1]
):
    print(f"  {feat:20s}: {imp:.4f}")

# Save
joblib.dump(model, "models/loan_model.pkl")
joblib.dump(scaler, "models/preprocessor.pkl")
joblib.dump(list(X.columns), "models/features.pkl")

print("\n💾 Model saved to models/loan_model.pkl")
print("💾 Preprocessor saved to models/preprocessor.pkl")
