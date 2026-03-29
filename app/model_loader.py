import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent.parent / "model" / "model.pkl"
DEFAULT_THRESHOLD = 0.2


class ModelLoader:
    _instance: "ModelLoader | None" = None
    _model: Any = None
    _loaded: bool = False

    def __new__(cls) -> "ModelLoader":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self) -> None:
        if self._loaded:
            return
        if not MODEL_PATH.exists():
            logger.warning("Model file not found at %s. Run model/train.py first.", MODEL_PATH)
            return
        try:
            self._model = joblib.load(MODEL_PATH)
            self._loaded = True
            logger.info("Model loaded successfully from %s", MODEL_PATH)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            raise

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model(self) -> Any:
        if not self._loaded:
            raise RuntimeError("Model is not loaded. Call load() first or run model/train.py.")
        return self._model

    @property
    def model_type(self) -> str | None:
        if not self._loaded:
            return None
        return type(self._model).__name__

    @property
    def feature_count(self) -> int | None:
        if not self._loaded:
            return None
        try:
            return self._model.n_features_in_
        except AttributeError:
            return None

    def predict_proba(self, features: np.ndarray) -> float:
        proba: np.ndarray = self.model.predict_proba(features)
        return float(proba[0][1])


model_loader = ModelLoader()


def get_risk_level(probability: float, threshold: float) -> str:
    if probability < threshold * 0.5:
        return "LOW"
    if probability < threshold:
        return "MEDIUM"
    return "HIGH"
