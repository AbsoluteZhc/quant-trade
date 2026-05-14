"""tests/test_dashboard_backtest.py — backtest detail logic tests."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools'))

import json
import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta
from pathlib import Path


def _make_synth_df(n=800):
    """Synthetic OHLCV + features DataFrame."""
    rng = np.random.default_rng(42)
    base = datetime(2026, 4, 1)
    close = 90000 + np.cumsum(rng.standard_normal(n) * 100)
    df = pd.DataFrame({
        "timestamp": [base + timedelta(minutes=15 * i) for i in range(n)],
        "symbol": ["BTC/USDT:USDT"] * n,
        "exchange": ["binance"] * n,
        "timeframe": ["15m"] * n,
        "open": close - 50,
        "high": close + 100,
        "low": close - 100,
        "close": close,
        "volume": rng.integers(100, 500, n).astype(float),
        "funding_rate": rng.standard_normal(n) * 0.0005,
        "open_interest": rng.integers(80000, 120000, n).astype(float),
    })
    from data_hub.features.preprocessing import compute_features
    return compute_features(df)


class TestRunBacktest:
    def test_run_backtest_returns_result_dict(self):
        from dashboard_backtest import run_backtest
        df = _make_synth_df()
        result = run_backtest(
            df=df,
            strategy="pump_coin_detector",
            symbol="BTC/USDT:USDT",
            timeframe="15m",
            period="30d",
            data_source="local",
        )
        assert "metadata" in result
        assert "ohlcv" in result
        assert "signals" in result
        assert "factor_series" in result
        assert "trades" in result
        assert result["metadata"]["symbol"] == "BTC/USDT:USDT"

    def test_run_backtest_ohlcv_matches_input(self):
        from dashboard_backtest import run_backtest
        df = _make_synth_df(n=600)
        result = run_backtest(df=df, strategy="pump_coin_detector",
                             symbol="BTC/USDT:USDT", timeframe="15m",
                             period="30d", data_source="local")
        assert len(result["ohlcv"]) == 600

    def test_run_backtest_factor_series_keys(self):
        from dashboard_backtest import run_backtest
        df = _make_synth_df()
        result = run_backtest(df=df, strategy="pump_coin_detector",
                             symbol="BTC/USDT:USDT", timeframe="15m",
                             period="30d", data_source="local")
        assert len(result["factor_series"]) > 0
        for key, values in result["factor_series"].items():
            assert len(values) == len(result["ohlcv"])


class TestSaveLoadResult:
    def test_save_and_load_roundtrip(self, tmp_path):
        from dashboard_backtest import save_backtest_result, load_backtest_result
        result = {
            "metadata": {"symbol": "BTC/USDT:USDT", "strategy": "test",
                         "timeframe": "15m", "period": "30d",
                         "created_at": "2026-05-14T10:00:00+08:00",
                         "data_source": "local"},
            "ohlcv": [{"timestamp": "2026-04-01", "open": 1, "high": 2,
                       "low": 0.5, "close": 1.5, "volume": 100}],
            "signals": [],
            "factor_series": {"f_test": [0.1]},
            "trades": [],
        }
        path = save_backtest_result(result, output_dir=tmp_path)
        assert path.exists()
        loaded = load_backtest_result(path)
        assert loaded["metadata"]["symbol"] == "BTC/USDT:USDT"
        assert len(loaded["ohlcv"]) == 1

    def test_list_backtest_results(self, tmp_path):
        from dashboard_backtest import save_backtest_result, list_backtest_results
        result = {
            "metadata": {"symbol": "X", "strategy": "s", "timeframe": "15m",
                         "period": "7d", "created_at": "2026-05-14T10:00:00+08:00",
                         "data_source": "local"},
            "ohlcv": [], "signals": [], "factor_series": {}, "trades": [],
        }
        save_backtest_result(result, output_dir=tmp_path)
        files = list_backtest_results(output_dir=tmp_path)
        assert len(files) >= 1
        assert files[0].name.startswith("backtest_detail_")
