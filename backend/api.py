import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn
import os

# ─────────────────────────────────────────────────────────────
# Load ML artifacts
# ─────────────────────────────────────────────────────────────
print("🔄 Loading ML model artifacts …")

try:
    model        = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    le_target    = joblib.load("label_encoder.pkl")
    feat_info    = joblib.load("feature_info.pkl")
    NUM_COLS     = feat_info["num_cols"]
    CAT_COLS     = feat_info["cat_cols"]
    ALL_FEATURES = feat_info["feature_names"]
    print(f"✅ Model loaded: {type(model).__name__}")
    print(f"   Classes : {le_target.classes_.tolist()}")
    print(f"   Features: {len(ALL_FEATURES)}")
except FileNotFoundError as e:
    print(f"❌ Model files not found: {e}")
    print("   Run  python train_model.py  first!")
    raise SystemExit(1)

# Load metrics if available
METRICS = {}
if os.path.exists("model_metrics.json"):
    with open("model_metrics.json") as f:
        METRICS = json.load(f)

# ─────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="CrashSight Pro API",
    description="Road Traffic Accident Severity Prediction By S Anjum",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Allow React frontend (any origin)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    # Core fields matching the RTA dataset
    Time_of_Accident: Optional[int]   = Field(12, ge=0, le=23, description="Hour of accident (0-23)")
    Day_of_Week: Optional[int]        = Field(1,  ge=0, le=6,  description="0=Mon…6=Sun")
    Age_band_of_driver: Optional[int] = Field(30, ge=18, le=80)
    Sex_of_driver: Optional[str]      = Field("Male", description="Male / Female")
    Educational_level: Optional[str]  = Field("Secondary")
    Vehicle_driver_relation: Optional[str] = Field("Private")
    Driving_experience: Optional[int] = Field(5,  ge=0, le=40)
    Type_of_vehicle: Optional[str]    = Field("Car")
    Owner_of_vehicle: Optional[str]   = Field("Private")
    Service_year_of_vehicle: Optional[int] = Field(5, ge=0, le=30)
    Defect_of_vehicle: Optional[str]  = Field("None")
    Area_accident_occured: Optional[str] = Field("Residential")
    Lanes_or_Medians: Optional[str]   = Field("Two-way (no median)")
    Road_allignment: Optional[str]    = Field("Dry")
    Types_of_Junction: Optional[str]  = Field("No junction")
    Road_surface_type: Optional[str]  = Field("Dry")
    Road_surface_conditions: Optional[str] = Field("Dry")
    Light_conditions: Optional[str]   = Field("Daylight")
    Weather_conditions: Optional[str] = Field("Clear")
    Type_of_collision: Optional[str]  = Field("Rear-end")
    Number_of_vehicles_involved: Optional[int] = Field(1, ge=1, le=10)
    Number_of_casualties: Optional[int]        = Field(1, ge=0, le=10)
    Vehicle_movement: Optional[str]   = Field("Going straight")
    Casualty_class: Optional[str]     = Field("Driver")
    Sex_of_casualty: Optional[str]    = Field("Male")
    Age_band_of_casualty: Optional[int] = Field(30, ge=0, le=80)
    Casualty_severity: Optional[str]  = Field("Slight Injury")
    Work_of_casuality: Optional[str]  = Field("Driver")
    Fitness_of_casuality: Optional[str] = Field("Normal")
    Pedestrian_movement: Optional[str] = Field("Not Pedestrian")
    Cause_of_accident: Optional[str]  = Field("No distancing")

class SeverityResponse(BaseModel):
    severity: str
    confidence: float
    probabilities: dict
    risk_score: float
    key_factors: list
    model_used: str
    classes: list

# ─────────────────────────────────────────────────────────────
# Helper: build risk factors explanation
# ─────────────────────────────────────────────────────────────
def get_risk_factors(req: PredictRequest, severity: str, proba: dict) -> list:
    factors = []
    if req.Time_of_Accident is not None and (req.Time_of_Accident >= 22 or req.Time_of_Accident <= 5):
        factors.append("Night-time driving increases collision risk")
    if req.Weather_conditions in ["Foggy","Rainy","Snowy"]:
        factors.append(f"{req.Weather_conditions} weather reduces visibility")
    if req.Road_surface_conditions in ["Wet","Snow","Flood"]:
        factors.append(f"{req.Road_surface_conditions} road surface reduces traction")
    if req.Light_conditions in ["Night-unlit","Dusk/Dawn"]:
        factors.append(f"Poor lighting: {req.Light_conditions}")
    if req.Type_of_collision in ["Head-on","Rollover"]:
        factors.append(f"High-impact collision type: {req.Type_of_collision}")
    if req.Driving_experience is not None and req.Driving_experience < 2:
        factors.append("Very low driving experience (<2 years)")
    if req.Age_band_of_driver is not None and req.Age_band_of_driver < 25:
        factors.append("Young driver (under 25) — higher risk group")
    if req.Fitness_of_casuality in ["Drunk","Fatigued"]:
        factors.append(f"Driver fitness issue: {req.Fitness_of_casuality}")
    if req.Number_of_vehicles_involved is not None and req.Number_of_vehicles_involved > 2:
        factors.append(f"Multi-vehicle crash ({req.Number_of_vehicles_involved} vehicles)")
    if req.Defect_of_vehicle not in ["None", None, ""]:
        factors.append(f"Vehicle defect: {req.Defect_of_vehicle}")
    if not factors:
        factors.append("Multiple combined risk factors detected")
    return factors[:5]

# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "app": "CrashSight Pro API",
        "version": "2.0.0",
        "status": "running",
        "model": type(model).__name__,
        "accuracy": METRICS.get("accuracy"),
        "endpoints": ["/predict", "/metrics", "/health", "/docs"],
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True, "model_type": type(model).__name__}

@app.get("/metrics")
def get_metrics():
    """Return model performance metrics for dashboard display."""
    if not METRICS:
        raise HTTPException(status_code=404, detail="Metrics file not found. Run train_model.py first.")
    return METRICS

@app.post("/predict", response_model=SeverityResponse)
def predict(req: PredictRequest):
    """
    Predict accident severity from input features.
    Returns severity class, confidence %, probabilities per class, and risk factors.
    """
    try:
       # Create dataframe from full request (all frontend fields)
        req_dict = req.dict()
        input_df = pd.DataFrame([req_dict])

        # Keep only trained features
        input_df = input_df.reindex(columns=ALL_FEATURES)
        print("EXPECTED FEATURES:", ALL_FEATURES)
        print("RECEIVED DATA:", req_dict)

        # Force correct types (FIXES your error)
        for col in input_df.columns:
            if col in NUM_COLS:
                input_df[col] = pd.to_numeric(input_df[col], errors="coerce").fillna(0)
            else:
                input_df[col] = input_df[col].astype(str).fillna("Unknown")

        # Remove problematic values
        input_df = input_df.replace([np.inf, -np.inf], 0)

        print("FINAL INPUT:\n", input_df)

        # Preprocess
        X_transformed = preprocessor.transform(input_df)

        # Predict
        pred_idx   = model.predict(X_transformed)[0]
        pred_proba = model.predict_proba(X_transformed)[0]

        severity    = le_target.inverse_transform([pred_idx])[0]
        confidence  = float(pred_proba[pred_idx]) * 100
        proba_dict  = {le_target.inverse_transform([i])[0]: round(float(p)*100, 1)
                       for i, p in enumerate(pred_proba)}

        # Risk score (0–10 scale)
        sev_weight = {"Slight Injury": 2.5, "Serious Injury": 6.0, "Fatal Injury": 9.5}
        risk_score = round(sev_weight.get(severity, 5.0) + (confidence - 60) / 40 * 1.5, 2)
        risk_score = max(0, min(10, risk_score))

        key_factors = get_risk_factors(req, severity, proba_dict)

        return SeverityResponse(
            severity=severity,
            confidence=round(confidence, 1),
            probabilities=proba_dict,
            risk_score=risk_score,
            key_factors=key_factors,
            model_used=type(model).__name__,
            classes=le_target.classes_.tolist(),
        )

    except Exception as e:
        print(" FULL ERROR:",e)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch")
def predict_batch(records: list[PredictRequest]):
    """Batch prediction for multiple records."""
    return [predict(r) for r in records]

# ─────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Starting CrashSight Pro API …")
    print("   Swagger docs → http://localhost:8000/docs")
    print("   Predict      → POST http://localhost:8000/predict\n")
    
port = int(os.environ.get("PORT", 8000))
uvicorn.run(app, host="0.0.0.0", port=port)

