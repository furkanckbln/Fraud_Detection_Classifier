import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.model_loader import model_loader
from app.routers.predict import router

TEMPLATES_DIR = Path(__file__).parent / "templates"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Production-ready REST API for real-time credit card fraud detection. "
        "Uses an XGBoost pipeline trained on the Kaggle creditcard.csv dataset with "
        "a tuned classification threshold of 0.2 for optimal precision-recall tradeoff."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=TEMPLATES_DIR)

app.include_router(router, tags=["Fraud Detection"])


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.on_event("startup")
async def startup_event() -> None:
    logger.info("Starting Fraud Detection API...")
    model_loader.load()
    if model_loader.is_loaded:
        logger.info("Model ready. Type: %s | Features: %d", model_loader.model_type, model_loader.feature_count or 0)
    else:
        logger.warning("Model not loaded. Train the model first: python model/train.py")
