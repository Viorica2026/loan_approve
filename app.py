from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np

app = FastAPI(title="Credit Card Loan Approval API")

# Static + templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model artifacts
model = joblib.load("models/loan_model.pkl")
scaler = joblib.load("models/preprocessor.pkl")
features = joblib.load("models/features.pkl")


# ---------- Pydantic schema ----------
class Applicant(BaseModel):
    age: int = Field(..., ge=18, le=100)
    income: float = Field(..., ge=0)
    credit_score: int = Field(..., ge=300, le=850)
    employment_years: int = Field(..., ge=0, le=60)
    loan_amount: float = Field(..., ge=0)
    existing_debt: float = Field(..., ge=0)
    num_credit_cards: int = Field(..., ge=0, le=30)
    late_payments: int = Field(..., ge=0, le=50)
    dependents: int = Field(..., ge=0, le=20)


# ---------- Routes ----------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.post("/predict")
async def predict(applicant: Applicant):
    data = pd.DataFrame([applicant.dict()])[features]
    scaled = scaler.transform(data)

    pred = int(model.predict(scaled)[0])
    proba = model.predict_proba(scaled)[0]

    return {
        "approved": bool(pred),
        "status": "APPROVED" if pred == 1 else "REJECTED",
        "approval_probability": round(float(proba[1]) * 100, 2),
        "rejection_probability": round(float(proba[0]) * 100, 2),
        "confidence": round(max(proba) * 100, 2),
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": True, "features": features}