"""Automated API tests for the SMS Spam Detector FastAPI service."""

from fastapi.testclient import TestClient
import pytest

from src.app import app


@pytest.fixture(scope="module")
def client():
    """Create a TestClient that triggers FastAPI lifespan startup/shutdown."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    """GET /health returns 200 and confirms the model is loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_clear_spam(client: TestClient) -> None:
    """POST /predict classifies an obvious spam SMS as spam=True."""
    payload = {
        "text": (
            "URGENT! You have won a FREE 1000 cash prize! "
            "Call 09061701461 now to claim your reward. Text WIN to 80085."
        )
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["spam"] is True
    assert isinstance(data["probability"], float)
    assert 0.5 <= data["probability"] <= 1.0


def test_predict_clear_ham(client: TestClient) -> None:
    """POST /predict classifies a normal everyday SMS as spam=False."""
    payload = {"text": "Hey, are we still meeting for lunch at 12:30 today?"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["spam"] is False
    assert isinstance(data["probability"], float)
    assert 0.0 <= data["probability"] < 0.5


@pytest.mark.parametrize("bad_text", ["", "   \t\n  "])
def test_predict_empty_input_returns_422(client: TestClient, bad_text: str) -> None:
    """POST /predict rejects empty or whitespace-only text with HTTP 422."""
    response = client.post("/predict", json={"text": bad_text})
    assert response.status_code == 422


def test_predict_over_max_length_returns_422(client: TestClient) -> None:
    """POST /predict rejects messages exceeding 1000 characters with HTTP 422."""
    response = client.post("/predict", json={"text": "a" * 1001})
    assert response.status_code == 422
