import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_health_reports_model_available():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_available"] is True


def test_valid_api_prediction():
    features = json.loads((ROOT / "example_input.json").read_text(encoding="utf-8"))["features"]
    response = client.post("/predict", json={"features": features})
    assert response.status_code == 200
    body = response.json()
    assert body["class_id"] in {0, 1}
    assert abs(body["probabilities"]["malignant"] + body["probabilities"]["benign"] - 1.0) < 1e-10


def test_api_rejects_invalid_feature_count_and_value():
    assert client.post("/predict", json={"features": [1.0] * 29}).status_code == 422
    assert client.post("/predict", json={"features": [True] * 30}).status_code == 422


def test_api_rejects_malformed_body():
    assert client.post("/predict", content="not-json", headers={"content-type": "application/json"}).status_code == 422
