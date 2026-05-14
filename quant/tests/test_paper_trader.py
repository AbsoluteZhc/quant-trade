"""tests/test_paper_trader.py — Unit tests for tools/paper_trader.py"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Allow importing from quant/ and tools/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))

from contracts import Signal
from paper_trader import generate_signals, write_signals


def _make_synthetic_df(rows: int = 1200) -> pd.DataFrame:
    """Create synthetic 15m OHLCV + derivatives DataFrame."""
    rng = np.random.default_rng(42)
    base_price = 60000.0
    timestamps = pd.date_range("2025-01-01", periods=rows, freq="15min")

    close = base_price + np.cumsum(rng.normal(0, 50, rows))
    high = close + rng.uniform(10, 100, rows)
    low = close - rng.uniform(10, 100, rows)
    open_ = close + rng.normal(0, 30, rows)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "symbol": "BTC/USDT:USDT",
        "exchange": "binance",
        "timeframe": "15m",
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": rng.uniform(100, 5000, rows),
        "funding_rate": rng.normal(0.0001, 0.0005, rows),
        "open_interest": rng.uniform(1e8, 5e8, rows),
    })
    return df


class TestGenerateSignals:
    def test_generate_signals_returns_list(self):
        """generate_signals returns a list (may be empty with random data)."""
        from data_hub.features.preprocessing import compute_features

        df = _make_synthetic_df(1200)
        df = compute_features(df)

        cfg = {
            "strategy": "pump_coin_factors",
            "train_window": 400,
            "test_window": 100,
            "min_strength": 0.05,
            "timeframe": "15m",
        }
        result = generate_signals(df, cfg)
        assert isinstance(result, list)
        # Each element (if any) should be a Signal
        for sig in result:
            assert isinstance(sig, Signal)


class TestWriteSignals:
    def test_write_signals_creates_jsonl_and_ready(self, tmp_path):
        """write_signals creates signal.jsonl and signal.ready with correct content."""
        sig = Signal(
            symbol="BTC/USDT:USDT",
            signal="BUY",
            strength=0.85,
            position=1.0,
            strategy="pump_coin_factors",
            factors={"f_momentum_20": 0.7},
        )
        cfg = {"signals_dir": str(tmp_path)}
        result_path = write_signals([sig], cfg)

        jsonl_path = tmp_path / "signal.jsonl"
        ready_path = tmp_path / "signal.ready"

        assert jsonl_path.exists()
        assert ready_path.exists()

        lines = jsonl_path.read_text().strip().split("\n")
        assert len(lines) == 1

        data = json.loads(lines[0])
        assert "signal_id" in data
        assert data["signal"] == "BUY"
        assert data["symbol"] == "BTC/USDT:USDT"

    def test_write_signals_overwrites_stale(self, tmp_path):
        """Second write_signals call overwrites (not appends) the first."""
        sig1 = Signal(symbol="BTC/USDT:USDT", signal="BUY", strength=0.8, strategy="s1")
        sig2 = Signal(symbol="ETH/USDT:USDT", signal="SELL", strength=0.9, strategy="s2")

        cfg = {"signals_dir": str(tmp_path)}

        write_signals([sig1], cfg)
        write_signals([sig2], cfg)

        jsonl_path = tmp_path / "signal.jsonl"
        lines = jsonl_path.read_text().strip().split("\n")
        assert len(lines) == 1

        data = json.loads(lines[0])
        assert data["symbol"] == "ETH/USDT:USDT"
        assert data["signal"] == "SELL"
