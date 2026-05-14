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
    if kind == "rsi":
        s = df[spec["source"]]
        w = spec["window"]
        delta = s.diff()
        gain = delta.clip(lower=0).rolling(w).mean()
        loss = (-delta.clip(upper=0)).rolling(w).mean()
        rs = gain / (loss + EPSILON)
        return 100 - 100 / (1 + rs)
    if kind == "atr":
        h = df["high"]
        l = df["low"]
        c = df["close"].shift(1)
        tr = pd.concat([h - l, (h - c).abs(), (l - c).abs()], axis=1).max(axis=1)
        return tr.rolling(spec["window"]).mean()
    if kind == "rolling_corr":
        return df[spec["source_a"]].rolling(spec["window"]).corr(df[spec["source_b"]])
    if kind == "slope":
        s = df[spec["source"]]
        w = spec["window"]
        x = np.arange(w, dtype=float)
        x -= x.mean()
        denom = (x * x).sum()
        return s.rolling(w).apply(lambda y: (x * (y - y.mean())).sum() / denom, raw=True)
    if kind == "obv":
        sign = np.sign(df["close"].diff()).fillna(0)
        return (df["volume"] * sign).cumsum()
    if kind == "diff":
        return df[spec["source"]].diff(spec.get("window", 1))
    if kind == "multiply":
        return df[spec["source_a"]] * df[spec["source_b"]]
    if kind == "sign":
        return np.sign(df[spec["source"]])
    raise ValueError(f"Unknown feature kind: {kind!r} (feature {name!r})")


def compute_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Compute features listed in config (defaults to config/features/default.yaml)."""
    if config is None:
        config = load_features_config()
    out = df.copy()
    for spec in config["features"]:
        # Skip features whose source columns don't exist (e.g., derivatives columns)
        source_keys = ["source", "source_a", "source_b", "numerator", "denominator"]
        missing = False
        for key in source_keys:
            if key in spec and spec[key] not in out.columns:
                missing = True
                break
        if missing:
            continue
        out[spec["name"]] = _apply(out, spec)
    return out
