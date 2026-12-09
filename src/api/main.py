import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, text

load_dotenv()

MODEL_PATH = Path("models/churn_artifacts.joblib")
state = {}


def get_db_url() -> str:
    return (
        f"postgresql+psycopg2://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
        f"@{os.getenv('POSTGRES_HOST', 'localhost')}:{os.getenv('POSTGRES_PORT', '5432')}"
        f"/{os.getenv('POSTGRES_DB')}"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts = joblib.load(MODEL_PATH)
    state["artifacts"] = artifacts
    state["explainer"] = shap.TreeExplainer(artifacts["shap_model"])
    state["engine"] = create_engine(get_db_url(), pool_pre_ping=True)
    yield
    state["engine"].dispose()


app = FastAPI(
    title="Game Churn & Engagement Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


class RiskFactor(BaseModel):
    feature: str
    feature_value: float
    shap_impact: float
    direction: str


class PredictionResponse(BaseModel):
    user_pseudo_id: str
    churn_probability: float
    risk_segment: str
    expected_engagement_sec_d4_d10: float
    top_risk_factors: list[RiskFactor]


def classify_risk(prob: float) -> str:
    if prob >= 0.75:
        return "HIGH"
    if prob >= 0.45:
        return "MEDIUM"
    return "LOW"


@app.get("/health")
def health_check():
    with state["engine"].connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"status": "ok", "model_loaded": "artifacts" in state}


@app.get("/metrics")
def model_metrics():
    return state["artifacts"]["metrics"]


@app.get("/predict/{user_id}", response_model=PredictionResponse)
def predict_user(user_id: str):
    query = text("SELECT * FROM features.user_d3_signals WHERE user_pseudo_id = :uid")
    df = pd.read_sql(query, state["engine"], params={"uid": user_id})
    if df.empty:
        raise HTTPException(status_code=404, detail=f"User not found: {user_id}")

    art = state["artifacts"]
    X_raw = df[art["num_cols"] + art["cat_cols"]]
    X_t = pd.DataFrame(
        art["preprocessor"].transform(X_raw),
        columns=art["feature_names"],
    )

    churn_prob = float(art["calibrated_model"].predict_proba(X_t)[0, 1])
    retained_eng = float(np.expm1(art["engagement_model"].predict(X_t)[0]))
    expected_eng = max(0.0, retained_eng * (1.0 - churn_prob))

    sv = state["explainer"].shap_values(X_t)
    if isinstance(sv, list):
        sv_row = sv[1][0]
    elif sv.ndim == 3:
        sv_row = sv[0, :, 1]
    else:
        sv_row = sv[0]

    top_idx = np.argsort(np.abs(sv_row))[::-1][:3]
    top_factors = [
        RiskFactor(
            feature=art["feature_names"][i],
            feature_value=round(float(X_t.iloc[0, i]), 4),
            shap_impact=round(float(sv_row[i]), 4),
            direction="increases_churn" if sv_row[i] > 0 else "decreases_churn",
        )
        for i in top_idx
    ]

    return PredictionResponse(
        user_pseudo_id=user_id,
        churn_probability=round(churn_prob, 4),
        risk_segment=classify_risk(churn_prob),
        expected_engagement_sec_d4_d10=round(expected_eng, 1),
        top_risk_factors=top_factors,
    )
