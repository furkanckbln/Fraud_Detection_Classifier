import numpy as np
from fastapi import APIRouter, HTTPException, status

from app.model_loader import DEFAULT_THRESHOLD, get_risk_level, model_loader
from app.schemas import (
    HealthResponse,
    PredictionResponse,
    ThresholdResponse,
    TransactionInput,
)

router = APIRouter()

FEATURE_ORDER = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount",
]


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict transaction fraud",
    description="Submit a transaction and receive a fraud prediction with probability and risk level.",
)
def predict(transaction: TransactionInput) -> PredictionResponse:
    if not model_loader.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please train the model first by running model/train.py.",
        )

    features = np.array([[getattr(transaction, f) for f in FEATURE_ORDER]], dtype=np.float64)

    try:
        fraud_probability = model_loader.predict_proba(features)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    is_fraud = fraud_probability >= DEFAULT_THRESHOLD
    risk_level = get_risk_level(fraud_probability, DEFAULT_THRESHOLD)

    return PredictionResponse(
        is_fraud=is_fraud,
        fraud_probability=round(fraud_probability, 6),
        risk_level=risk_level,
        threshold=DEFAULT_THRESHOLD,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns the current health status of the API and model loading state.",
)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if model_loader.is_loaded else "degraded",
        model_loaded=model_loader.is_loaded,
        model_type=model_loader.model_type,
        feature_count=model_loader.feature_count,
    )


@router.get(
    "/threshold",
    response_model=ThresholdResponse,
    summary="Get current threshold",
    description="Returns the current classification threshold and its risk level boundaries.",
)
def threshold() -> ThresholdResponse:
    return ThresholdResponse(
        threshold=DEFAULT_THRESHOLD,
        description=(
            "Optimal threshold of 0.2 derived from precision-recall curve analysis "
            "on the creditcard.csv dataset. Balances fraud recall against false positive rate."
        ),
        risk_levels={
            f"LOW": f"fraud_probability < {DEFAULT_THRESHOLD * 0.5:.2f}",
            f"MEDIUM": f"{DEFAULT_THRESHOLD * 0.5:.2f} <= fraud_probability < {DEFAULT_THRESHOLD:.2f}",
            f"HIGH": f"fraud_probability >= {DEFAULT_THRESHOLD:.2f}",
        },
    )
