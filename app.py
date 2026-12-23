from contextlib import asynccontextmanager
from pathlib import Path
import sys
import warnings

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "ensemble_model.pkl"
STATIC_DIR = BASE_DIR / "static"
EDA_DIR = BASE_DIR / "eda"


class FeatureEngineering(BaseEstimator, TransformerMixin):
    """Exact feature engineering pipeline from notebook/main.ipynb."""

    def init(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "id" in X.columns:
            X = X.drop("id", axis=1)
        X["risk_chest-pain"] = (X["Chest pain type"] > 2).astype(int)
        X["high-thal"] = (X["Thallium"] >= 6).astype(int)
        X["vessel_severity"] = X["Number of vessels fluro"].map({
            0: 0,
            1: 1,
            2: 2,
            3: 3,
        })
        X["risk-Slope of ST"] = X["Slope of ST"].map({
            1: 0,
            2: 1,
            3: 2,
        })
        X["chol_high"] = (X["Cholesterol"] >= 240).astype(int)
        X["bp_high"] = (X["BP"] >= 140).astype(int)
        X["age_bp"] = X["Age"] * X["bp_high"]
        X["age_chest_pain"] = X["Age"] * X["Chest pain type"]
        return X


# Ensure pickle resolves __main__.FeatureEngineering regardless of how uvicorn is launched
if "__main__" in sys.modules:
    setattr(sys.modules["__main__"], "FeatureEngineering", FeatureEngineering)

_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _model = joblib.load(MODEL_PATH)
    yield
    _model = None


app = FastAPI(
    title="Heart Disease Prediction using Ensemble Machine Learning",
    description="XGBoost + LightGBM Soft Voting Ensemble API by Anmol Kumar Rai (245UAI020)",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if EDA_DIR.exists():
    app.mount("/eda", StaticFiles(directory=str(EDA_DIR)), name="eda")


class PatientFeatures(BaseModel):
    age: int = Field(..., ge=18, le=120, description="Patient age in years")
    sex: int = Field(..., ge=0, le=1, description="Sex (1 = Male, 0 = Female)")
    chest_pain_type: int = Field(..., ge=1, le=4, description="Chest pain type (1-4)")
    bp: int = Field(..., ge=60, le=250, description="Resting blood pressure (mm Hg)")
    cholesterol: int = Field(..., ge=80, le=650, description="Serum cholesterol (mg/dl)")
    fbs_over_120: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1 = True, 0 = False)")
    ekg_results: int = Field(..., ge=0, le=2, description="Resting EKG results (0, 1, 2)")
    max_hr: int = Field(..., ge=50, le=230, description="Maximum heart rate achieved (bpm)")
    exercise_angina: int = Field(..., ge=0, le=1, description="Exercise induced angina (1 = Yes, 0 = No)")
    st_depression: float = Field(..., ge=0.0, le=10.0, description="ST depression induced by exercise")
    slope_of_st: int = Field(..., ge=1, le=3, description="Slope of peak exercise ST segment (1-3)")
    number_of_vessels_fluro: int = Field(..., ge=0, le=3, description="Number of major vessels colored by fluoroscopy (0-3)")
    thallium: int = Field(..., description="Thallium stress test result (3, 6, or 7)")


@app.get("/")
async def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/api/predict")
async def predict(features: PatientFeatures):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    if features.thallium not in (3, 6, 7):
        raise HTTPException(status_code=422, detail="Thallium must be 3, 6, or 7")

    row = pd.DataFrame([{
        "id": 0,
        "Age": features.age,
        "Sex": features.sex,
        "Chest pain type": features.chest_pain_type,
        "BP": features.bp,
        "Cholesterol": features.cholesterol,
        "FBS over 120": features.fbs_over_120,
        "EKG results": features.ekg_results,
        "Max HR": features.max_hr,
        "Exercise angina": features.exercise_angina,
        "ST depression": features.st_depression,
        "Slope of ST": features.slope_of_st,
        "Number of vessels fluro": features.number_of_vessels_fluro,
        "Thallium": features.thallium,
    }])

    fe = FeatureEngineering()
    transformed = fe.transform(row)

    pred = int(_model.predict(row)[0])
    prob = float(_model.predict_proba(row)[0, 1])

    if prob < 0.30:
        risk_level = "Low Risk"
    elif prob < 0.65:
        risk_level = "Moderate Risk"
    else:
        risk_level = "High Risk"

    engineered = {
        "risk_chest_pain": int(transformed["risk_chest-pain"].iloc[0]),
        "high_thal": int(transformed["high-thal"].iloc[0]),
        "vessel_severity": int(transformed["vessel_severity"].iloc[0]),
        "risk_slope_of_st": int(transformed["risk-Slope of ST"].iloc[0]),
        "chol_high": int(transformed["chol_high"].iloc[0]),
        "bp_high": int(transformed["bp_high"].iloc[0]),
        "age_bp": int(transformed["age_bp"].iloc[0]),
        "age_chest_pain": int(transformed["age_chest_pain"].iloc[0]),
    }

    return {
        "prediction": pred,
        "label": "Presence" if pred == 1 else "Absence",
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 2),
        "risk_level": risk_level,
        "engineered_features": engineered,
    }


@app.get("/api/project-info")
async def project_info():
    return {
        "title": "Heart Disease Prediction using Ensemble Machine Learning",
        "author": {"name": "Anmol Kumar Rai", "roll_number": "245UAI020"},
        "dataset": {
            "source": "Kaggle Heart Disease Dataset",
            "problem_type": "Binary Classification",
            "target_column": "Heart Disease",
            "classes": {"0": "Absence of Heart Disease", "1": "Presence of Heart Disease"},
            "total_records": 630000,
            "missing_values": 0,
            "class_counts": {"Absence": 347546, "Presence": 282454},
        },
        "metrics": {
            "roc_auc_test": 0.9558,
            "cv_strategy": "Stratified 5-Fold Cross Validation",
            "optuna_best_cv_auc": 0.9556,
        },
        "correlations": [
            {"feature": "Thallium", "corr": 0.6058},
            {"feature": "Chest pain type", "corr": 0.4607},
            {"feature": "Exercise angina", "corr": 0.4419},
            {"feature": "Number of vessels fluro", "corr": 0.4386},
            {"feature": "ST depression", "corr": 0.4306},
            {"feature": "Slope of ST", "corr": 0.4151},
            {"feature": "Sex", "corr": 0.3424},
            {"feature": "EKG results", "corr": 0.2190},
            {"feature": "Age", "corr": 0.2121},
            {"feature": "Cholesterol", "corr": 0.0828},
        ],
        "presets": [
            {
                "name": "High-Risk Sample (Row #0 — Presence)",
                "actual": "Presence",
                "data": {
                    "age": 58, "sex": 1, "chest_pain_type": 4, "bp": 152,
                    "cholesterol": 239, "fbs_over_120": 0, "ekg_results": 0,
                    "max_hr": 158, "exercise_angina": 1, "st_depression": 3.6,
                    "slope_of_st": 2, "number_of_vessels_fluro": 2, "thallium": 7,
                },
            },
            {
                "name": "Low-Risk Sample (Row #1 — Absence)",
                "actual": "Absence",
                "data": {
                    "age": 52, "sex": 1, "chest_pain_type": 1, "bp": 125,
                    "cholesterol": 325, "fbs_over_120": 0, "ekg_results": 2,
                    "max_hr": 171, "exercise_angina": 0, "st_depression": 0.0,
                    "slope_of_st": 1, "number_of_vessels_fluro": 0, "thallium": 3,
                },
            },
            {
                "name": "Severe Multi-Vessel Sample (Row #4 — Presence)",
                "actual": "Presence",
                "data": {
                    "age": 58, "sex": 1, "chest_pain_type": 4, "bp": 140,
                    "cholesterol": 234, "fbs_over_120": 0, "ekg_results": 2,
                    "max_hr": 125, "exercise_angina": 1, "st_depression": 3.8,
                    "slope_of_st": 2, "number_of_vessels_fluro": 3, "thallium": 3,
                },
            },
        ],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
