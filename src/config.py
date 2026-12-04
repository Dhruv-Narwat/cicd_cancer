"""Central configuration so experiments only need edits in one place."""
from pathlib import Path

ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Hyperparameters for RandomForestClassifier
MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Quality gates enforced by the tests (and therefore by CI)
MIN_ACCURACY = 0.94
MIN_RECALL = 0.90  # recall on the malignant class matters most in this domain
