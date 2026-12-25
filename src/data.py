"""Data ingestion: load the Telco churn CSV (or a synthetic stand-in), validate and clean it.

Cleaning here is strictly row-by-row (type fixes only). Nothing is imputed or scaled,
because any statistic learned from the data must be fitted after the train/test split.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, RAW_CSV, SYNTHETIC_CSV

log = logging.getLogger(__name__)

TARGET = "Churn"
ID_COL = "customerID"

EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

ADDON_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


# --------------------------------------------------------------------------- synthetic data
def generate_synthetic(n_rows: int = 10_000, seed: int = RANDOM_STATE,
                       churn_rate: float = 0.265) -> pd.DataFrame:
    """Create Telco-shaped data with realistic churn drivers and the same data traps."""
    rng = np.random.default_rng(seed)
    n = n_rows

    def yes_no(p):
        return np.where(rng.random(n) < p, "Yes", "No")

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24])
    tenure = np.select(
        [contract == "Month-to-month", contract == "One year"],
        [np.ceil(rng.exponential(16, n)), np.ceil(rng.uniform(1, 72, n))],
        default=np.ceil(72 - rng.exponential(18, n)),
    )
    tenure = np.clip(tenure, 1, 72).astype(int)
    tenure[rng.random(n) < 0.0015] = 0  # brand-new customers -> blank TotalCharges (real trap)

    senior = (rng.random(n) < 0.16).astype(int)
    partner = yes_no(0.48)
    dependents = np.where(partner == "Yes", yes_no(0.50), yes_no(0.10))

    phone = yes_no(0.90)
    multiple = np.where(phone == "Yes", yes_no(0.47), "No phone service")
    internet = rng.choice(["Fiber optic", "DSL", "No"], n, p=[0.44, 0.34, 0.22])
    has_net = internet != "No"
    addon_probs = {"OnlineSecurity": 0.35, "OnlineBackup": 0.40, "DeviceProtection": 0.40,
                   "TechSupport": 0.35, "StreamingTV": 0.50, "StreamingMovies": 0.50}
    addons = {c: np.where(has_net, yes_no(p), "No internet service") for c, p in addon_probs.items()}

    paperless = yes_no(0.59)
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21],
    )

    addon_price = {"OnlineSecurity": 5, "OnlineBackup": 5, "DeviceProtection": 5,
                   "TechSupport": 5, "StreamingTV": 10, "StreamingMovies": 10}
    monthly = (
        20.0 * (phone == "Yes")
        + 5.0 * (multiple == "Yes")
        + np.select([internet == "DSL", internet == "Fiber optic"], [25.0, 50.0], 0.0)
        + sum(addon_price[c] * (addons[c] == "Yes") for c in addon_price)
        + rng.normal(0, 3, n)
    )
    monthly = np.round(np.clip(monthly, 18.25, 118.75), 2)
    total = np.round(monthly * tenure * rng.uniform(0.9, 1.1, n), 2)

    # Churn drivers (log-odds): month-to-month, short tenure, fiber / high bills, e-check.
    z = (
        1.30 * (contract == "Month-to-month")
        - 1.20 * (contract == "Two year")
        - 0.035 * tenure
        + 0.90 * (internet == "Fiber optic")
        - 0.50 * (internet == "No")
        + 0.012 * (monthly - 65)
        + 0.45 * (payment == "Electronic check")
        + 0.30 * senior
        + 0.25 * (paperless == "Yes")
        - 0.35 * (addons["TechSupport"] == "Yes")
        - 0.35 * (addons["OnlineSecurity"] == "Yes")
        - 0.15 * (partner == "Yes")
        - 0.15 * (dependents == "Yes")
        + rng.normal(0, 0.3, n)
    )
    lo, hi = -10.0, 10.0  # bisection on the intercept to hit the target churn rate
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() < churn_rate:
            lo = mid
        else:
            hi = mid
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-(z + mid))), "Yes", "No")

    letters = rng.integers(65, 91, size=(n, 5))
    ids = [f"{i:04d}-" + "".join(map(chr, row)) for i, row in enumerate(letters)]

    df = pd.DataFrame({
        "customerID": ids, "gender": rng.choice(["Male", "Female"], n), "SeniorCitizen": senior,
        "Partner": partner, "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet, **addons, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": [" " if t == 0 else f"{v:.2f}" for t, v in zip(tenure, total)],
        "Churn": churn,
    })[EXPECTED_COLUMNS]

    # Extra real-world traps: a few genuinely missing values.
    df.loc[rng.random(n) < 0.005, "PaymentMethod"] = np.nan
    df.loc[rng.random(n) < 0.003, "MonthlyCharges"] = np.nan
    return df


# --------------------------------------------------------------------------- load / validate / clean
def load_raw(path: Path = RAW_CSV, force_synthetic: bool = False) -> tuple[pd.DataFrame, str]:
    """Load the real Kaggle CSV if present, otherwise generate and load synthetic data."""
    if not force_synthetic and Path(path).exists():
        log.info("Loading real dataset: %s", path)
        return pd.read_csv(path), "kaggle"

    log.warning("Real CSV not found (or --synthetic given): generating synthetic data")
    SYNTHETIC_CSV.parent.mkdir(parents=True, exist_ok=True)
    generate_synthetic().to_csv(SYNTHETIC_CSV, index=False)
    # Read it back through the same CSV path as real data, so dtypes behave identically.
    return pd.read_csv(SYNTHETIC_CSV), "synthetic"


def validate_schema(df: pd.DataFrame) -> None:
    """Fail fast if columns or target labels are not what the pipeline expects."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    bad_labels = set(df[TARGET].dropna().unique()) - {"Yes", "No"}
    if bad_labels or df[TARGET].isna().any():
        raise ValueError(f"Unexpected Churn labels: {bad_labels or 'missing values'}")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fix types row by row. Returns the cleaned frame and a report of what changed."""
    validate_schema(df)
    df = df.copy()
    n_before = len(df)

    dupes = df[ID_COL].duplicated()
    df = df.loc[~dupes]

    raw = df["TotalCharges"].astype("string")
    stripped = raw.str.strip()
    blank = stripped.eq("").fillna(False).astype(bool)
    numeric = pd.to_numeric(stripped.mask(blank), errors="coerce").astype(float)
    unparseable = numeric.isna() & raw.notna() & ~blank
    df["TotalCharges"] = numeric
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)

    report = {
        "rows_in": n_before,
        "rows_out": len(df),
        "duplicate_ids_dropped": int(dupes.sum()),
        "totalcharges_blank_to_nan": int(blank.sum()),
        "totalcharges_unparseable_to_nan": int(unparseable.sum()),
        "blank_row_ids": df.loc[blank, ID_COL].tolist(),
        "missing_after_clean": {c: int(v) for c, v in df.isna().sum().items() if v},
        "churn_rate": float(df[TARGET].mean()),
    }
    log.info("Cleaned TotalCharges: %d blank strings -> NaN, %d unparseable -> NaN",
             report["totalcharges_blank_to_nan"], report["totalcharges_unparseable_to_nan"])
    log.info("Missing values left for the pipeline to impute: %s", report["missing_after_clean"])
    return df, report
