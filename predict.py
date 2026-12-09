"""Validated command-line and reusable inference for the trained pipeline."""

from __future__ import annotations

import argparse
import json
import math
import numbers
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
FEATURE_NAMES_PATH = ROOT / "feature_names.json"
CLASS_NAMES = {0: "Malignant", 1: "Benign"}


class InputValidationError(ValueError):
    """Raised when inference input cannot safely be converted to model features."""


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[Any, list[str]]:
    """Load the serialized full pipeline and its required ordered feature names."""
    if not MODEL_PATH.exists() or not FEATURE_NAMES_PATH.exists():
        raise FileNotFoundError("Model artifacts are missing. Run 'python train.py' before prediction.")
    try:
        model = joblib.load(MODEL_PATH)
        feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not load model artifacts: {exc}") from exc
    if not isinstance(feature_names, list) or len(feature_names) != 30 or not all(isinstance(name, str) for name in feature_names):
        raise RuntimeError("feature_names.json is malformed; it must contain exactly 30 feature names.")
    return model, feature_names


def validate_features(features: Any) -> list[float]:
    """Validate exactly 30 finite, non-boolean numeric scalar values."""
    if not isinstance(features, list):
        raise InputValidationError("'features' must be a one-dimensional JSON array containing exactly 30 numeric values.")
    if len(features) != 30:
        raise InputValidationError(f"Exactly 30 feature values are required; received {len(features)}.")
    validated: list[float] = []
    for position, value in enumerate(features, start=1):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise InputValidationError(f"Feature {position} must be a numeric value, not {type(value).__name__}.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise InputValidationError(f"Feature {position} must be finite; NaN and infinity are not allowed.")
        validated.append(numeric_value)
    return validated


def predict_features(features: Any) -> dict[str, Any]:
    """Return a prediction and correctly class-mapped probabilities for one valid feature row."""
    values = validate_features(features)
    model, feature_names = load_artifacts()
    frame = pd.DataFrame([values], columns=feature_names)
    class_id = int(model.predict(frame)[0])
    probabilities = model.predict_proba(frame)[0]
    class_positions = {int(label): index for index, label in enumerate(model.classes_)}
    if 0 not in class_positions or 1 not in class_positions:
        raise RuntimeError("Loaded model does not expose both expected classes 0 and 1.")
    return {
        "class_id": class_id,
        "prediction": CLASS_NAMES[class_id],
        "probabilities": {
            "malignant": float(probabilities[class_positions[0]]),
            "benign": float(probabilities[class_positions[1]]),
        },
        "disclaimer": "Educational use only; this is not a clinically validated diagnostic system.",
    }


def read_input_file(path_text: str) -> list[Any]:
    """Read either {\"features\": [...]} or a raw JSON feature list from a file."""
    path = Path(path_text)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists() or not path.is_file():
        raise InputValidationError(f"Input file does not exist or is not a file: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"Could not parse JSON input file: {exc}") from exc
    if isinstance(payload, dict):
        if "features" not in payload:
            raise InputValidationError("JSON object must include a 'features' field.")
        return payload["features"]
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict breast cancer class from 30 ordered numerical features.")
    parser.add_argument("--input", required=True, help="Path to JSON containing {'features': [30 values]}.")
    args = parser.parse_args()
    try:
        result = predict_features(read_input_file(args.input))
    except (InputValidationError, FileNotFoundError, RuntimeError) as exc:
        print(f"Prediction error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
