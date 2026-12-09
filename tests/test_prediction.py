import json
from pathlib import Path

import pytest

from predict import InputValidationError, load_artifacts, predict_features, read_input_file, validate_features

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def valid_features():
    return json.loads((ROOT / "example_input.json").read_text(encoding="utf-8"))["features"]


def test_serialized_model_loads():
    model, names = load_artifacts()
    assert len(names) == 30
    assert set(model.classes_) == {0, 1}


def test_valid_prediction_and_probability_mapping(valid_features):
    result = predict_features(valid_features)
    model, names = load_artifacts()
    direct_probabilities = model.predict_proba(__import__("pandas").DataFrame([valid_features], columns=names))[0]
    positions = {int(label): index for index, label in enumerate(model.classes_)}
    assert result["class_id"] in {0, 1}
    assert result["prediction"] in {"Malignant", "Benign"}
    assert 0 <= result["probabilities"]["malignant"] <= 1
    assert 0 <= result["probabilities"]["benign"] <= 1
    assert result["probabilities"]["malignant"] + result["probabilities"]["benign"] == pytest.approx(1.0)
    assert result["probabilities"]["malignant"] == pytest.approx(direct_probabilities[positions[0]])
    assert result["probabilities"]["benign"] == pytest.approx(direct_probabilities[positions[1]])


@pytest.mark.parametrize("features", [[1.0] * 29, [1.0] * 31, "not-a-list", [[1.0] * 30]])
def test_wrong_count_or_dimension_rejected(features):
    with pytest.raises(InputValidationError):
        validate_features(features)


@pytest.mark.parametrize("value", ["text", None, True, float("nan"), float("inf"), float("-inf")])
def test_invalid_feature_values_rejected(value):
    features = [1.0] * 30
    features[7] = value
    with pytest.raises(InputValidationError):
        validate_features(features)


def test_missing_and_malformed_json_files_rejected(tmp_path):
    with pytest.raises(InputValidationError):
        read_input_file(str(tmp_path / "missing.json"))
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(InputValidationError):
        read_input_file(str(malformed))
