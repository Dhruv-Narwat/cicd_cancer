"""Data loading and splitting."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_SIZE


def load_data():
    """Return the Breast Cancer Wisconsin dataset as (X, y, feature_names, target_names)."""
    data = load_breast_cancer()
    return data.data, data.target, list(data.feature_names), list(data.target_names)


def get_splits():
    """Stratified train/test split so class balance is preserved in both sets."""
    X, y, _, _ = load_data()
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
