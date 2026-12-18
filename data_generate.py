import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1000

os.makedirs("data", exist_ok=True)

age = np.random.randint(21, 65, N)
income = np.random.randint(15000, 150000, N)
credit_score = np.random.randint(300, 850, N)
employment_years = np.random.randint(0, 30, N)
loan_amount = np.random.randint(1000, 50000, N)
existing_debt = np.random.randint(0, 40000, N)
num_credit_cards = np.random.randint(0, 10, N)
late_payments = np.random.randint(0, 10, N)
dependents = np.random.randint(0, 5, N)

# Rule-based approval logic (simulating real-world patterns)
approval = []
for i in range(N):
    score = 0
    if credit_score[i] >= 700: score += 40
    elif credit_score[i] >= 600: score += 25
    elif credit_score[i] >= 500: score += 10

    if income[i] > 60000: score += 25
    elif income[i] > 30000: score += 15

    if existing_debt[i] < 10000: score += 15
    elif existing_debt[i] < 25000: score += 8

    if late_payments[i] == 0: score += 10
    elif late_payments[i] <= 2: score += 5

    if employment_years[i] >= 5: score += 10
    elif employment_years[i] >= 2: score += 5

    score -= num_credit_cards[i] * 1
    approval.append(1 if score >= 55 else 0)

df = pd.DataFrame({
    "age": age,
    "income": income,
    "credit_score": credit_score,
    "employment_years": employment_years,
    "loan_amount": loan_amount,
    "existing_debt": existing_debt,
    "num_credit_cards": num_credit_cards,
    "late_payments": late_payments,
    "dependents": dependents,
    "approved": approval
})

df.to_csv("data/credit_card_data.csv", index=False)

print("✅ Dataset generated successfully!")
print(df.head())
print("\nApproval distribution:")
print(df["approved"].value_counts())
print(f"\nApproval rate: {df['approved'].mean()*100:.2f}%")