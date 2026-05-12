"""data_hub/features/preprocessing.py"""
import pandas as pd
import numpy as np


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators and rolling statistics to OHLCV DataFrame."""
    df = df.copy()
    close = df["close"]

    # Returns
    df["returns_1"] = close.pct_change(1)
    df["returns_5"] = close.pct_change(5)
    df["returns_20"] = close.pct_change(20)

    # Simple moving averages
    df["sma_20"] = close.rolling(20).mean()
    df["sma_50"] = close.rolling(50).mean()

    # Volatility
    df["volatility_20"] = df["returns_1"].rolling(20).std()

    # Volume
    df["volume_sma_20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_sma_20"]

    # Price position within recent range
    df["high_20"] = df["high"].rolling(20).max()
    df["low_20"] = df["low"].rolling(20).min()
    df["price_position_20"] = (close - df["low_20"]) / (df["high_20"] - df["low_20"] + 1e-10)

    # Z-score of returns
    df["zscore_returns_20"] = (df["returns_1"] - df["returns_1"].rolling(20).mean()) / (
        df["returns_1"].rolling(20).std() + 1e-10
    )

    return df
