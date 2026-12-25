"""Shared fixtures: build the dataset and fit both models once per test session."""
import pytest

from src.data import clean, load_raw
from src.features import add_features, split_data
from src.train import make_forest, make_logistic


@pytest.fixture(scope="session")
def raw_df():
    df, _ = load_raw()  # real CSV if present, otherwise synthetic (same as run_all.py)
    return df


@pytest.fixture(scope="session")
def clean_df(raw_df):
    df, report = clean(raw_df)
    return add_features(df), report


@pytest.fixture(scope="session")
def splits(clean_df):
    return split_data(clean_df[0])


@pytest.fixture(scope="session")
def models(splits):
    X_train, _, y_train, _ = splits
    return {
        "lr": make_logistic().fit(X_train, y_train),
        "rf": make_forest(n_estimators=100).fit(X_train, y_train),
    }
