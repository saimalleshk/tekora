from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
import joblib
import os

app = FastAPI(title="Fraud Detection API")

Instrumentator().instrument(app).expose(app, endpoint="/metrics")

# Load model
model_path = os.path.join(os.path.dirname(__file__), "model", "fraud_model.pkl")
model = joblib.load(model_path)

@app.get("/")
def root():
    return {"status": "ok", "service": "fraud-detection", "version": "v1"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: dict):
    features = [[
        data.get("amount", 0),
        data.get("hour_of_day", 12),
        data.get("is_international", 0),
        data.get("distance_from_home", 0),
        data.get("previous_transactions_last_24h", 1)
    ]]
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]
    return {
        "prediction": int(prediction),
        "is_fraud": bool(prediction == 1),
        "fraud_probability": round(float(probability), 4)
    }
