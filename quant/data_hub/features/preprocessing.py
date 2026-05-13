"""data_hub/features/preprocessing.py — config-driven feature engine."""
import pandas as pd
import numpy as np
from data_hub.features.config_loader import load_features_config


EPSILON = 1e-10


def _apply(df: pd.DataFrame, spec: dict) -> pd.Series:
    kind = spec["kind"]
    name = spec["name"]

    if kind == "pct_change":
        return df[spec["source"]].pct_change(spec["window"])
    if kind == "rolling_mean":
        return df[spec["source"]].rolling(spec["window"]).mean()
    if kind == "rolling_std":
        return df[spec["source"]].rolling(spec["window"]).std()
    if kind == "rolling_max":
        return df[spec["source"]].rolling(spec["window"]).max()
    if kind == "rolling_min":
        return df[spec["source"]].rolling(spec["window"]).min()
    if kind == "rolling_zscore":
        s = df[spec["source"]]
        w = spec["window"]
        return (s - s.rolling(w).mean()) / (s.rolling(w).std() + EPSILON)
    if kind == "ratio":
        return df[spec["numerator"]] / (df[spec["denominator"]] + EPSILON)
    if kind == "price_position":
        high = df[spec["high_col"]]
        low = df[spec["low_col"]]
        close = df[spec["close_col"]]
        return (close - low) / (high - low + EPSILON)
    raise ValueError(f"Unknown feature kind: {kind!r} (feature {name!r})")


def compute_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Compute features listed in config (defaults to config/features/default.yaml)."""
    if config is None:
        config = load_features_config()
    out = df.copy()
    for spec in config["features"]:
        out[spec["name"]] = _apply(out, spec)
    return out
