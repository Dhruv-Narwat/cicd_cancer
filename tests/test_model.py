import json

import pytest

from src.config import MIN_ACCURACY, MIN_RECALL
from src.data import load_data
from src.model import train_model


@pytest.fixture(scope="module")
def trained():
    return train_model()


def test_model_accuracy(trained):
    _, metrics = trained
    assert metrics["accuracy"] >= MIN_ACCURACY


def test_malignant_recall(trained):
    _, metrics = trained
    assert metrics["recall_malignant"] >= MIN_RECALL


def test_data_shape():
    X, y, feature_names, target_names = load_data()
    assert X.shape == (569, 30)
    assert len(y) == 568
    assert len(feature_names) == 30
    assert len(target_names) == 2


def test_predictions_are_valid(trained):
    model, _ = trained
    X, _, _, _ = load_data()
    preds = model.predict(X[:10])
    assert set(preds).issubset({0, 1})


def test_training_is_reproducible():
    _, m1 = train_model()
    _, m2 = train_model()
    assert m1["accuracy"] == m2["accuracy"]


def test_artifacts_saved(tmp_path, monkeypatch):
    import src.model as model_module

    monkeypatch.setattr(model_module, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(model_module, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(model_module, "METRICS_PATH", tmp_path / "metrics.json")

    train_model(save=True)

    assert (tmp_path / "model.joblib").exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert "accuracy" in saved
