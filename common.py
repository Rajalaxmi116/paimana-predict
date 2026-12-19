"""Shared schema + feature engineering for the PAIMANA predictive system."""
import numpy as np
import pandas as pd

CAT = ["ministry", "sector", "state", "agency", "contract_type"]
NUM = [
    "sanctioned_cost_cr", "planned_duration_months", "start_year", "months_elapsed",
    "land_acquired_pct", "clearance_delay_months", "num_packages",
    "physical_progress_pct", "financial_progress_pct",
    "cuf_planned", "cuf_actual",
    # derived
    "cuf_gap", "progress_gap", "elapsed_pct", "schedule_slip",
]
CUF_FEATS = ["cuf_planned", "cuf_actual", "cuf_gap"]
TARGETS = {"cost": "cost_overrun_pct", "time": "time_overrun_pct"}


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cuf_gap"] = df["cuf_actual"] - df["cuf_planned"]          # negative = under-performing
    df["progress_gap"] = df["financial_progress_pct"] - df["physical_progress_pct"]
    df["elapsed_pct"] = df["months_elapsed"] / df["planned_duration_months"] * 100
    df["schedule_slip"] = df["elapsed_pct"] - df["physical_progress_pct"]
    return df


def build_features(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    X = add_derived(df)[CAT + NUM].copy()
    for c in CAT:  # LightGBM rejects special characters (&, comma, spaces) in feature names
        X[c] = X[c].astype(str).str.replace(r"[^0-9A-Za-z]+", "_", regex=True)
    X = pd.get_dummies(X, columns=CAT, prefix_sep="__", dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X.astype(float)


def feature_group(col: str) -> str:
    """'sector__Roads' -> 'sector'; numeric columns map to themselves."""
    return col.split("__")[0]


def risk_from_predictions(cost_pred, time_pred):
    score = 100 * np.clip(0.5 * np.asarray(cost_pred) / 40 + 0.5 * np.asarray(time_pred) / 80, 0, 1)
    band = pd.cut(score, [-1, 30, 55, 101], labels=["Low", "Medium", "High"]).astype(str)
    return score, band
