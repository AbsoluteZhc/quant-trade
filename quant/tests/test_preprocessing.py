"""tests/test_preprocessing.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pandas as pd
from datetime import datetime, timedelta
from data_hub.features.preprocessing import compute_features


def make_df(n: int) -> pd.DataFrame:
    """Create a minimal OHLCV DataFrame for testing."""
    base = datetime(2026, 5, 12)
    close_prices = [50000 + i * 100 + (i % 20) * 50 for i in range(n)]
    return pd.DataFrame({
        "timestamp": [base + timedelta(hours=i) for i in range(n)],
        "symbol": ["BTC/USDT"] * n,
        "open": [p * 0.99 for p in close_prices],
        "high": [p * 1.01 for p in close_prices],
        "low": [p * 0.98 for p in close_prices],
        "close": close_prices,
        "volume": [100.0 + i * 10 for i in range(n)],
    })


def test_compute_features_adds_sma():
    """compute_features should add SMA columns."""
    df = make_df(50)
    result = compute_features(df)
    assert "sma_20" in result.columns
    assert result["sma_20"].iloc[:19].isna().all()   # first 19 NaN
    assert not result["sma_20"].iloc[19:].isna().any()


def test_compute_features_adds_returns():
    df = make_df(50)
    result = compute_features(df)
    assert "returns_1" in result.columns
    assert "returns_5" in result.columns


def test_compute_features_adds_rolling_vol():
    df = make_df(50)
    result = compute_features(df)
    assert "volatility_20" in result.columns
