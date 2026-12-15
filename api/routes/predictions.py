from functools import lru_cache

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from api.schemas import BatchRequest, PredictionRequest, PredictionResponse
from src.config.settings import EVAL_DIR, MODEL_DIR
from src.explainability.shap_analysis import explain
from src.features.build_features import engineer_features
from src.retention.recommendations import recommendation, risk_tier

router = APIRouter(tags=["predictions"])


@lru_cache(maxsize=1)
def load_model(path, modified):
    # The modification time changes the cache key after retraining.
    model = joblib.load(path)
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Missing prediction method")
    return model


def get_model():
    try:
        champion = (EVAL_DIR / "champion_model.txt").read_text().splitlines()[0].strip()
        if champion not in {"xgboost", "random_forest", "logistic_regression"}:
            raise ValueError("Unknown model")
        path = MODEL_DIR / f"{champion}.joblib"
        return champion, load_model(path, path.stat().st_mtime_ns)
    except Exception as error:
        raise HTTPException(503, "Prediction model unavailable.") from error


def customer_features(payloads):
    data = pd.DataFrame(payloads)
    data.columns = [key.replace("_", " ").title() for key in data.columns]
    return engineer_features(data)


@router.get("/model/info")
def model_info():
    champion, model = get_model()
    return {"model": champion, "features": list(model.feature_names_in_),
            "explanations_available": champion == "xgboost"}


@router.post("/explain")
def explain_prediction(request: PredictionRequest, http: Request):
    champion, model = get_model()
    if champion != "xgboost":
        raise HTTPException(status_code=503, detail="Explanations require an XGBoost champion.")
    row = customer_features([request.model_dump()])
    baseline, contributions, probabilities = explain(model, row)
    ordered = contributions.iloc[0].sort_values(key=abs, ascending=False)
    http.state.model = champion
    http.state.customers = 1
    return {
        "model": champion,
        "churn_probability": float(probabilities[0]),
        "baseline_log_odds": baseline,
        "contributions_log_odds": ordered.to_dict(),
    }


def predict_rows(model, customers):
    payloads = [customer.model_dump() for customer in customers]
    features = customer_features(payloads)
    probabilities = model.predict_proba(features)[:, 1]
    results = []
    for payload, probability in zip(payloads, probabilities, strict=True):
        probability = float(probability)
        if not 0 <= probability <= 1:
            raise ValueError("Invalid model probability")
        reason, action = recommendation(payload)
        results.append(PredictionResponse(
            churn_probability=round(probability, 6),
            risk_tier=risk_tier(probability),
            recommended_action=action,
            risk_reason=reason,
            retention_priority_score=round(probability * 100, 2),
        ))
    return results


def score_customers(customers, http):
    champion, model = get_model()
    results = predict_rows(model, customers)
    http.state.model = champion
    http.state.customers = len(results)
    return results


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, http: Request):
    return score_customers([request], http)[0]


@router.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchRequest, http: Request):
    return score_customers(request.customers, http)
