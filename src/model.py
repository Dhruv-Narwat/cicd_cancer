"""Model training, evaluation and persistence."""
import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACT_DIR, METRICS_PATH, MODEL_PARAMS, MODEL_PATH
from src.data import get_splits


def build_pipeline():
    # Scaling is not required by random forests, but keeping it in the pipeline
    # makes it trivial to swap in a scale-sensitive model (SVM, LogReg, ...).
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(**MODEL_PARAMS)),
        ]
    )


def train_model(save=False):
    """Train the pipeline and return (model, metrics dict)."""
    X_train, X_test, y_train, y_test = get_splits()

    model = build_pipeline()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # In sklearn's breast cancer data, class 0 = malignant, 1 = benign.
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision_malignant": float(precision_score(y_test, preds, pos_label=0)),
        "recall_malignant": float(recall_score(y_test, preds, pos_label=0)),
        "f1_macro": float(f1_score(y_test, preds, average="macro")),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }

    if save:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    return model, metrics


if __name__ == "__main__":
    _, m = train_model(save=True)
    print(f"Model Accuracy: {m['accuracy']:.4f}")
    print(f"Malignant Recall: {m['recall_malignant']:.4f}")
    print(f"Macro F1: {m['f1_macro']:.4f}")
