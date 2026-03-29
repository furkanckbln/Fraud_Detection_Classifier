"""
Train an XGBoost fraud detection model on creditcard.csv and save it as model/model.pkl.

Usage:
    python model/train.py [--data PATH] [--threshold FLOAT]

Expected CSV columns: Time, V1–V28, Amount, Class
  Class=1 → fraud, Class=0 → legitimate

The script:
  1. Loads and validates the dataset
  2. Builds a Pipeline(StandardScaler → XGBClassifier) with tuned hyperparameters
  3. Evaluates on a stratified test split (precision, recall, F1, ROC-AUC, PR-AUC)
  4. Saves the fitted pipeline to model/model.pkl via joblib
"""

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODEL_OUTPUT_PATH = BASE_DIR / "model.pkl"

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COL = "Class"

# Best hyperparameters from prior tuning
XGB_PARAMS: dict = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.7,
    "colsample_bytree": 0.9,
    "min_child_weight": 2,
    "gamma": 0,
    "reg_alpha": 0.0001,
    "reg_lambda": 10.0,
    "scale_pos_weight": 299.74,
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "use_label_encoder": False,
    "random_state": 42,
    "n_jobs": -1,
}

DEFAULT_THRESHOLD = 0.2


def load_data(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    logger.info("Loading dataset from %s ...", data_path)
    df = pd.read_csv(data_path)

    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    fraud_count = int(y.sum())
    total = len(y)
    logger.info(
        "Dataset loaded: %d rows | %d fraud (%.4f%%) | %d legitimate",
        total,
        fraud_count,
        100 * fraud_count / total,
        total - fraud_count,
    )
    return X, y


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", XGBClassifier(**XGB_PARAMS)),
        ]
    )


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> None:
    y_proba: np.ndarray = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS  (threshold=%.2f)", threshold)
    logger.info("=" * 60)
    logger.info("ROC-AUC  : %.4f", roc_auc)
    logger.info("PR-AUC   : %.4f", pr_auc)
    logger.info("\nClassification Report:\n%s", classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    logger.info("Confusion Matrix  →  TN=%d  FP=%d  FN=%d  TP=%d", tn, fp, fn, tp)
    logger.info("=" * 60)


def train(data_path: Path, threshold: float) -> None:
    X, y = load_data(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info("Train size: %d | Test size: %d", len(X_train), len(X_test))

    pipeline = build_pipeline()
    logger.info("Training XGBoost pipeline with %d estimators...", XGB_PARAMS["n_estimators"])
    pipeline.fit(X_train, y_train)
    logger.info("Training complete.")

    evaluate(pipeline, X_test, y_test, threshold)

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_OUTPUT_PATH)
    logger.info("Model saved to %s", MODEL_OUTPUT_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud detection XGBoost model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to creditcard.csv (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Classification threshold for evaluation (default: {DEFAULT_THRESHOLD})",
    )
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{args.data}'. "
            "Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it in the data/ directory at the project root (or pass --data <path>)."
        )

    train(args.data, args.threshold)


if __name__ == "__main__":
    main()
