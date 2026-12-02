"""FastAPI inference service for the SMS Spam Detector."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import joblib
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "spam_model.joblib"


class PredictRequest(BaseModel):
    """Validated SMS payload for spam classification."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="SMS message text (non-empty, max 1000 characters).",
    )

    @field_validator("text")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        """Reject whitespace-only strings with a 422 validation error."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("SMS text must not be empty or whitespace only.")
        return stripped


class PredictResponse(BaseModel):
    """Spam prediction and calibrated probability score."""

    spam: bool
    probability: float


class HealthResponse(BaseModel):
    """Service health status."""

    status: str
    model_loaded: bool


def resolve_model_path() -> Path:
    """Resolve model path from MODEL_PATH env var or default models directory."""
    env_path = os.getenv("MODEL_PATH")
    return Path(env_path) if env_path else DEFAULT_MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized scikit-learn pipeline once at application startup."""
    model_path = resolve_model_path()
    if not model_path.exists():
        raise RuntimeError(
            f"Trained model not found at '{model_path}'. Run 'python -m src.train' first."
        )
    app.state.model = joblib.load(model_path)
    yield
    app.state.model = None


app = FastAPI(
    title="SMS Spam Detector API",
    description="Classify SMS messages as spam or ham with a probability score.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS so browser clients (e.g., a React frontend) can call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return service health and whether the model is loaded."""
    model_loaded = getattr(request.app.state, "model", None) is not None
    return HealthResponse(status="ok", model_loaded=model_loaded)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict whether an SMS message is spam and return its spam probability."""
    model: Any = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    proba = float(model.predict_proba([payload.text])[0][1])
    is_spam = bool(proba >= 0.5)
    return PredictResponse(spam=is_spam, probability=round(proba, 4))
