"""test_features_config.py — YAML-driven feature computation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pandas as pd
import numpy as np
from data_hub.features.preprocessing import compute_features
from data_hub.features.config_loader import load_features_config


def _sample_df(n=100):
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.standard_normal(n))
    return pd.DataFrame({
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": rng.integers(1000, 5000, size=n).astype(float),
    })


def test_default_config_produces_legacy_columns():
    df = _sample_df()
    features = compute_features(df)  # no config arg -> uses default YAML
    for col in ["returns_1", "returns_5", "returns_20", "sma_20", "sma_50",
                "volatility_20", "volume_sma_20", "volume_ratio",
                "high_20", "low_20", "price_position_20", "zscore_returns_20"]:
        assert col in features.columns, f"missing {col}"


def test_custom_config_only_computes_requested():
    df = _sample_df()
    config = {"features": [
        {"name": "returns_1", "kind": "pct_change", "source": "close", "window": 1},
        {"name": "vol_30", "kind": "rolling_std", "source": "returns_1", "window": 30},
    ]}
    features = compute_features(df, config=config)
    assert "returns_1" in features.columns
    assert "vol_30" in features.columns
    assert "sma_20" not in features.columns  # not requested


def test_dependency_ordering():
    """volume_ratio depends on volume_sma_20 being computed first."""
    df = _sample_df()
    config = {"features": [
        {"name": "volume_sma_20", "kind": "rolling_mean", "source": "volume", "window": 20},
        {"name": "volume_ratio", "kind": "ratio", "numerator": "volume",
         "denominator": "volume_sma_20"},
    ]}
    features = compute_features(df, config=config)
    assert not features["volume_ratio"].iloc[25:].isna().all()


def test_load_features_config_default_path():
    config = load_features_config()
    names = [f["name"] for f in config["features"]]
    assert "sma_20" in names
    assert "volatility_50" in names  # Phase 2 addition


def test_unknown_kind_raises():
    df = _sample_df()
    config = {"features": [{"name": "bogus", "kind": "nonexistent", "source": "close", "window": 5}]}
    try:
        compute_features(df, config=config)
    except ValueError as e:
        assert "nonexistent" in str(e)
    else:
        raise AssertionError("expected ValueError")
