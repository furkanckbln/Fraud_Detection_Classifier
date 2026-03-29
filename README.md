# Fraud Detection API

**Production-ready REST API for real-time credit card fraud detection**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-FF6600?style=flat)
![Swagger](https://img.shields.io/badge/Swagger_UI-/docs-85EA2D?style=flat&logo=swagger&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat)

---

A FastAPI service that scores credit card transactions for fraud in real time using a tuned XGBoost pipeline. The model is trained on 284,807 transactions from the Kaggle creditcard dataset, achieving 0.981 ROC-AUC with a precision-recall-optimized threshold of 0.2 — chosen specifically to minimize missed frauds over false positives, which matters in a banking context. The codebase follows production conventions: singleton model loading, Pydantic v2 schema validation, typed responses, and interactive Swagger UI out of the box.

---

## Demo

**Normal transaction — correctly classified as legitimate:**

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 0, "Amount": 149.62,
    "V1": -1.3598, "V2": -0.0728, "V3": 2.5363, "V4": 1.3782, "V5": -0.3383,
    "V6": 0.4624,  "V7": 0.2396,  "V8": 0.0987, "V9": 0.3638, "V10": 0.0908,
    "V11": -0.5516, "V12": -0.6178, "V13": -0.9914, "V14": -0.3112, "V15": 1.4682,
    "V16": -0.4704, "V17": 0.2080,  "V18": 0.0258,  "V19": 0.4040,  "V20": 0.2514,
    "V21": -0.0183, "V22": 0.2778,  "V23": -0.1105, "V24": 0.0669,  "V25": 0.1285,
    "V26": -0.1891, "V27": 0.1336,  "V28": -0.0211
  }'
```

```json
{
  "is_fraud": false,
  "fraud_probability": 0.000152,
  "risk_level": "LOW",
  "threshold": 0.2
}
```

**Fraud transaction — correctly flagged:**

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 406, "Amount": 0,
    "V1": -2.3122, "V2": 1.9519,  "V3": -1.6096, "V4": 3.9979,  "V5": -0.5220,
    "V6": -1.4265, "V7": -2.5374, "V8": 1.3913,  "V9": -2.7700, "V10": -2.7722,
    "V11": 3.2020,  "V12": -2.8992, "V13": -0.5955, "V14": -4.2890, "V15": 0.3898,
    "V16": -1.1407, "V17": -2.8304, "V18": -0.0168, "V19": 0.4165,  "V20": 0.1260,
    "V21": 0.5176,  "V22": -0.0357, "V23": -0.4655, "V24": -0.2196, "V25": -0.1677,
    "V26": -0.2723, "V27": 0.1144,  "V28": -0.1830
  }'
```

```json
{
  "is_fraud": true,
  "fraud_probability": 0.997882,
  "risk_level": "HIGH",
  "threshold": 0.2
}
```

---

## Model Performance

Evaluated on a stratified 20% hold-out split (56,961 transactions, 98 fraud cases).

| Metric            | Value         |
|-------------------|---------------|
| ROC-AUC           | 0.981         |
| PR-AUC            | 0.881         |
| Recall (Fraud)    | 87%           |
| Precision (Fraud) | 79%           |
| False Negatives   | 13 / 98       |
| Threshold         | 0.2           |

The threshold was lowered from the default 0.5 to 0.2 based on the precision-recall curve. At 0.2, the model catches 87% of fraud cases while keeping false positives at an acceptable rate — the right tradeoff when the cost of a missed fraud outweighs the cost of a manual review.

---

## Project Structure

```
fraud-detection-api/
├── app/
│   ├── main.py              # FastAPI application, startup lifecycle, UI route
│   ├── routers/
│   │   └── predict.py       # POST /predict  GET /health  GET /threshold
│   ├── schemas.py           # Pydantic v2 request and response models
│   ├── model_loader.py      # Singleton model loader + risk level logic
│   └── templates/
│       └── index.html       # Web UI (dark theme, embedded CSS/JS)
├── model/
│   ├── train.py             # Training pipeline: StandardScaler → XGBoost
│   └── model.pkl            # Serialized model artifact  [git-ignored]
├── data/
│   └── creditcard.csv       # Kaggle dataset  [git-ignored]
├── requirements.txt
└── README.md
```

---

## Quick Start

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Train the model**

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/`, then:

```bash
python model/train.py
```

The script trains the pipeline, prints a full evaluation report (ROC-AUC, PR-AUC, classification report, confusion matrix), and saves `model/model.pkl`.

**3. Run the API**

```bash
uvicorn app.main:app --reload
```

| Interface   | URL                            |
|-------------|--------------------------------|
| Web UI      | http://localhost:8000          |
| Swagger UI  | http://localhost:8000/docs     |
| ReDoc       | http://localhost:8000/redoc    |

---

## API Reference

| Method | Endpoint     | Description                                              |
|--------|--------------|----------------------------------------------------------|
| `POST` | `/predict`   | Score a transaction. Returns fraud probability and risk level. |
| `GET`  | `/health`    | Model load status, type, and feature count.              |
| `GET`  | `/threshold` | Current threshold value and risk level boundaries.       |

### `POST /predict`

**Request body** — all 30 features as `float`:

```
Time, Amount, V1 – V28
```

**Response:**

| Field               | Type     | Description                                   |
|---------------------|----------|-----------------------------------------------|
| `is_fraud`          | `bool`   | `true` when `fraud_probability >= threshold`  |
| `fraud_probability` | `float`  | Raw model output probability [0.0, 1.0]       |
| `risk_level`        | `string` | `LOW` / `MEDIUM` / `HIGH`                     |
| `threshold`         | `float`  | Classification threshold applied (0.2)        |

**Risk level boundaries:**

| Level    | Condition                               |
|----------|-----------------------------------------|
| `LOW`    | `fraud_probability < 0.10`              |
| `MEDIUM` | `0.10 ≤ fraud_probability < 0.20`       |
| `HIGH`   | `fraud_probability ≥ 0.20`              |

---

## Key Design Decisions

- **Recall-focused optimization.** In fraud detection, a missed fraud (false negative) is far more costly than a false alarm that gets reviewed. The model and threshold were tuned to maximize recall on the minority class rather than overall accuracy.

- **Threshold 0.2 instead of 0.5.** The default 0.5 threshold yields poor recall on a dataset where fraud is 0.17% of transactions. Threshold selection was done by inspecting the full precision-recall curve and picking the operating point that best balances both metrics in a banking context.

- **Singleton model loader.** `model_loader.py` uses the singleton pattern to deserialize `model.pkl` exactly once at application startup. Subsequent requests reuse the same in-memory object, keeping prediction latency low and avoiding repeated disk I/O.

- **Pydantic v2 schema validation.** Every incoming request is validated against a typed schema before reaching the model. Invalid field types or out-of-range values (e.g. negative `Amount`) are rejected with a structured 422 response before any inference runs.

---

## Dataset

This project uses the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset published by the Machine Learning Group at Université Libre de Bruxelles (ULB).

- 284,807 transactions over two days in September 2013
- 492 fraud cases (0.172% of all transactions)
- Features V1–V28 are the result of PCA transformation (original features are not disclosed for confidentiality)
- `Time` and `Amount` are the only non-transformed features

The dataset file (`creditcard.csv`) is not included in this repository. Download it from Kaggle and place it at `data/creditcard.csv`.

---

*Built by **Furkan Çakılan** — Ege University, Computer Engineering*
