from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    Time: float = Field(..., description="Seconds elapsed between this transaction and the first transaction in the dataset")
    Amount: float = Field(..., ge=0.0, description="Transaction amount")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "Time": 406.0,
                "Amount": 149.62,
                "V1": -1.3598071,
                "V2": -0.0727811,
                "V3": 2.5363467,
                "V4": 1.3781553,
                "V5": -0.3383208,
                "V6": 0.4623878,
                "V7": 0.2395986,
                "V8": 0.0986979,
                "V9": 0.3637870,
                "V10": 0.0907941,
                "V11": -0.5515995,
                "V12": -0.6178009,
                "V13": -0.9913898,
                "V14": -0.3111694,
                "V15": 1.4681770,
                "V16": -0.4704005,
                "V17": 0.2079708,
                "V18": 0.0257906,
                "V19": 0.4039936,
                "V20": 0.2514121,
                "V21": -0.0183068,
                "V22": 0.2778376,
                "V23": -0.1104738,
                "V24": 0.0669280,
                "V25": 0.1285394,
                "V26": -0.1891148,
                "V27": 0.1335584,
                "V28": -0.0210530,
            }
        }
    }


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: str = Field(..., pattern="^(LOW|MEDIUM|HIGH)$")
    threshold: float = Field(..., ge=0.0, le=1.0)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: str | None
    feature_count: int | None


class ThresholdResponse(BaseModel):
    threshold: float
    description: str
    risk_levels: dict[str, str]
