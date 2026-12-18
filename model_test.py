import joblib
import pandas as pd
import numpy as np

# Load artifacts
model = joblib.load("models/loan_model.pkl")
scaler = joblib.load("models/preprocessor.pkl")
features = joblib.load("models/features.pkl")

print("✅ Model loaded successfully!\n")

# Sample test cases
samples = [
    {
        "age": 35, "income": 80000, "credit_score": 750,
        "employment_years": 8, "loan_amount": 20000,
        "existing_debt": 5000, "num_credit_cards": 2,
        "late_payments": 0, "dependents": 2
    },
    {
        "age": 24, "income": 25000, "credit_score": 480,
        "employment_years": 1, "loan_amount": 30000,
        "existing_debt": 15000, "num_credit_cards": 4,
        "late_payments": 5, "dependents": 0
    },
    {
        "age": 45, "income": 55000, "credit_score": 620,
        "employment_years": 12, "loan_amount": 15000,
        "existing_debt": 20000, "num_credit_cards": 3,
        "late_payments": 2, "dependents": 1
    }
]

print("=" * 60)
for i, s in enumerate(samples, 1):
    df = pd.DataFrame([s])[features]
    scaled = scaler.transform(df)
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]

    status = "✅ APPROVED" if pred == 1 else "❌ REJECTED"
    print(f"Sample {i}: {status}")
    print(f"  → Approval Probability: {proba[1]*100:.2f}%")
    print(f"  → Rejection Probability: {proba[0]*100:.2f}%")
    print("-" * 60)

# Batch test on entire dataset
df_all = pd.read_csv("data/credit_card_data.csv")
X_all = df_all[features]
y_all = df_all["approved"]
y_pred = model.predict(scaler.transform(X_all))

from sklearn.metrics import accuracy_score
print(f"\n📊 Full Dataset Accuracy: {accuracy_score(y_all, y_pred)*100:.2f}%")