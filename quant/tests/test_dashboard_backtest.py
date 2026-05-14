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


class TestPairSignals:
    def test_basic_buy_sell_pair(self):
        from dashboard_backtest import pair_signals_to_trades
        ohlcv = [
            {"timestamp": "2026-04-01T00:00:00", "open": 100, "high": 110, "low": 90, "close": 105, "volume": 50},
            {"timestamp": "2026-04-01T00:15:00", "open": 105, "high": 115, "low": 95, "close": 110, "volume": 60},
            {"timestamp": "2026-04-01T00:30:00", "open": 110, "high": 120, "low": 100, "close": 115, "volume": 70},
        ]
        signals = [
            {"timestamp": "2026-04-01T00:00:00", "signal": "BUY", "strength": 0.7, "position": 1.0, "factors": {}},
            {"timestamp": "2026-04-01T00:30:00", "signal": "SELL", "strength": 0.6, "position": 0.0, "factors": {}},
        ]
        trades = pair_signals_to_trades(signals, ohlcv)
        assert len(trades) == 1
        assert trades[0]["direction"] == "LONG"
        assert trades[0]["pnl_pct"] == pytest.approx((115 - 105) / 105, abs=1e-4)

    def test_short_trade(self):
        from dashboard_backtest import pair_signals_to_trades
        ohlcv = [
            {"timestamp": "2026-04-01T00:00:00", "open": 100, "high": 110, "low": 90, "close": 105, "volume": 50},
            {"timestamp": "2026-04-01T00:15:00", "open": 105, "high": 115, "low": 95, "close": 100, "volume": 60},
        ]
        signals = [
            {"timestamp": "2026-04-01T00:00:00", "signal": "OPEN_SHORT", "strength": 0.8, "position": 1.0, "factors": {}},
            {"timestamp": "2026-04-01T00:15:00", "signal": "CLOSE_SHORT", "strength": 0.5, "position": 0.0, "factors": {}},
        ]
        trades = pair_signals_to_trades(signals, ohlcv)
        assert len(trades) == 1
        assert trades[0]["direction"] == "SHORT"
        assert trades[0]["pnl_pct"] == pytest.approx((105 - 100) / 105, abs=1e-4)

    def test_consecutive_opens_close_previous(self):
        from dashboard_backtest import pair_signals_to_trades
        ohlcv = [
            {"timestamp": "2026-04-01T00:00:00", "open": 100, "high": 110, "low": 90, "close": 100, "volume": 50},
            {"timestamp": "2026-04-01T00:15:00", "open": 100, "high": 115, "low": 95, "close": 110, "volume": 60},
            {"timestamp": "2026-04-01T00:30:00", "open": 110, "high": 120, "low": 100, "close": 120, "volume": 70},
        ]
        signals = [
            {"timestamp": "2026-04-01T00:00:00", "signal": "BUY", "strength": 0.7, "position": 1.0, "factors": {}},
            {"timestamp": "2026-04-01T00:15:00", "signal": "BUY", "strength": 0.8, "position": 1.0, "factors": {}},
        ]
        trades = pair_signals_to_trades(signals, ohlcv)
        # First BUY closed at second BUY's timestamp, second BUY is trailing open
        assert len(trades) == 2
        assert trades[0]["pnl_pct"] is not None
        assert trades[1]["pnl_pct"] is None  # trailing open

    def test_trailing_open_has_no_pnl(self):
        from dashboard_backtest import pair_signals_to_trades
        ohlcv = [
            {"timestamp": "2026-04-01T00:00:00", "open": 100, "high": 110, "low": 90, "close": 105, "volume": 50},
        ]
        signals = [
            {"timestamp": "2026-04-01T00:00:00", "signal": "BUY", "strength": 0.7, "position": 1.0, "factors": {}},
        ]
        trades = pair_signals_to_trades(signals, ohlcv)
        assert len(trades) == 1
        assert trades[0]["exit_time"] is None
        assert trades[0]["pnl_pct"] is None


class TestStatistics:
    def test_compute_statistics_basic(self):
        from dashboard_backtest import compute_statistics
        trades = [
            {"pnl_pct": 0.05, "entry_time": "a", "exit_time": "b", "direction": "LONG",
             "entry_strength": 0.7, "exit_strength": 0.5, "position": 1.0, "stake_amount": None},
            {"pnl_pct": -0.02, "entry_time": "c", "exit_time": "d", "direction": "LONG",
             "entry_strength": 0.6, "exit_strength": 0.4, "position": 1.0, "stake_amount": None},
            {"pnl_pct": 0.03, "entry_time": "e", "exit_time": "f", "direction": "LONG",
             "entry_strength": 0.8, "exit_strength": 0.3, "position": 1.0, "stake_amount": None},
        ]
        stats = compute_statistics(trades)
        assert stats["total"] == 3
        assert stats["win_rate"] == pytest.approx(2 / 3, abs=0.01)
        assert stats["total_pnl"] == pytest.approx(0.06, abs=0.001)
        assert stats["max_drawdown"] >= 0
        assert stats["profit_factor"] > 0

    def test_compute_statistics_empty(self):
        from dashboard_backtest import compute_statistics
        stats = compute_statistics([])
        assert stats["total"] == 0
        assert stats["win_rate"] == 0

    def test_compute_statistics_ignores_open_trades(self):
        from dashboard_backtest import compute_statistics
        trades = [
            {"pnl_pct": 0.05, "entry_time": "a", "exit_time": "b", "direction": "LONG",
             "entry_strength": 0.7, "exit_strength": 0.5, "position": 1.0, "stake_amount": None},
            {"pnl_pct": None, "entry_time": "c", "exit_time": None, "direction": "LONG",
             "entry_strength": 0.6, "exit_strength": None, "position": 1.0, "stake_amount": None},
        ]
        stats = compute_statistics(trades)
        assert stats["total"] == 1


class TestChartBuilder:
    def test_build_figure_returns_plotly_figure(self):
        from dashboard_backtest import build_backtest_figure
        import plotly.graph_objects as go
        ohlcv = [
            {"timestamp": f"2026-04-01T{h:02d}:00:00", "open": 100+h, "high": 110+h,
             "low": 90+h, "close": 105+h, "volume": 50+h}
            for h in range(20)
        ]
        signals = [
            {"timestamp": "2026-04-01T05:00:00", "signal": "BUY", "strength": 0.7,
             "position": 1.0, "factors": {"f_test": 0.5}},
            {"timestamp": "2026-04-01T15:00:00", "signal": "SELL", "strength": 0.6,
             "position": 0.0, "factors": {"f_test": -0.3}},
        ]
        factor_series = {"f_test": [0.1 * i for i in range(20)]}
        fig = build_backtest_figure(ohlcv, signals, factor_series, selected_factors=["f_test"])
        assert isinstance(fig, go.Figure)

    def test_build_figure_no_factors_selected(self):
        from dashboard_backtest import build_backtest_figure
        import plotly.graph_objects as go
        ohlcv = [
            {"timestamp": f"2026-04-01T{h:02d}:00:00", "open": 100+h, "high": 110+h,
             "low": 90+h, "close": 105+h, "volume": 50+h}
            for h in range(10)
        ]
        fig = build_backtest_figure(ohlcv, [], {}, selected_factors=[])
        assert isinstance(fig, go.Figure)

    def test_build_figure_subplot_count(self):
        from dashboard_backtest import build_backtest_figure
        ohlcv = [
            {"timestamp": f"2026-04-01T{h:02d}:00:00", "open": 100, "high": 110,
             "low": 90, "close": 105, "volume": 50}
            for h in range(10)
        ]
        factor_series = {"f_a": [0.1]*10, "f_b": [0.2]*10, "f_c": [0.3]*10}
        fig = build_backtest_figure(ohlcv, [], factor_series, selected_factors=["f_a", "f_b"])
        # rows = 1 (kline) + 2 (factors) + 1 (volume) = 4
        assert len(fig.data) >= 3  # candlestick + 2 factor lines + volume bar


class TestIntegration:
    """Full pipeline: run_backtest → save → load → build_figure → compute_statistics."""

    def test_full_pipeline(self, tmp_path):
        from dashboard_backtest import (
            run_backtest, save_backtest_result, load_backtest_result,
            build_backtest_figure, compute_statistics,
        )
        import plotly.graph_objects as go

        df = _make_synth_df(n=800)
        result = run_backtest(
            df=df, strategy="pump_coin_detector", symbol="BTC/USDT:USDT",
            timeframe="15m", period="30d", data_source="local",
        )

        # Save and reload
        path = save_backtest_result(result, output_dir=tmp_path)
        loaded = load_backtest_result(path)

        # Build chart
        factor_names = list(loaded["factor_series"].keys())
        selected = factor_names[:2] if len(factor_names) >= 2 else factor_names
        fig = build_backtest_figure(
            loaded["ohlcv"], loaded["signals"],
            loaded["factor_series"], selected_factors=selected,
        )
        assert isinstance(fig, go.Figure)

        # Statistics
        stats = compute_statistics(loaded["trades"])
        assert "total" in stats
        assert "win_rate" in stats
        assert "sharpe" in stats
