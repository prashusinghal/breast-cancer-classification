"""Optional FastAPI service for the serialized educational model."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from predict import InputValidationError, load_artifacts, predict_features

app = FastAPI(title="Breast Cancer Classification API", version="1.0.0")


class PredictionRequest(BaseModel):
    features: list[Any]


@app.get("/")
def root() -> dict[str, str]:
    return {
        "project": "Breast Cancer Classification - Leakage-Safe ML Pipeline",
        "disclaimer": "Educational use only; not a clinically validated diagnostic system.",
    }


@app.get("/health")
def health() -> dict[str, object]:
    try:
        load_artifacts()
        return {"status": "ok", "model_available": True}
    except (FileNotFoundError, RuntimeError):
        return {"status": "unavailable", "model_available": False}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, object]:
    try:
        return predict_features(request.features)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
