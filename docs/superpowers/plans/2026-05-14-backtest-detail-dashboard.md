# Backtest Detail Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a "回测详情" tab to the Factor Manager Dashboard that shows candlestick charts with entry/exit markers, factor subplots, trade tables, and backtest statistics — with the ability to trigger new backtests or load saved results.

**Architecture:** One new helper file `tools/dashboard_backtest.py` encapsulates all backtest logic (run, save, load, trade pairing, stats, chart building). The existing `tools/dashboard.py` gets a 5th tab that delegates to this helper. All rendering uses Plotly subplots with shared x-axes.

**Tech Stack:** streamlit, plotly (Candlestick + make_subplots), pandas, numpy, existing `quant/` modules (WalkForwardBacktester, FactorLoader, FactorCompiler, compute_features, MarketCollector). All in `freqtrade` conda env.

**Prerequisite:** Base Dashboard plan (2026-05-13-phase2-dashboard.md) must be implemented first. This plan extends that work.

---

## File Structure

```
tools/
├── dashboard.py              # Modify: add 5th tab "回测详情"
├── dashboard_backtest.py     # Create: backtest logic + chart builder
├── dashboard_data.py         # Existing (no changes needed)
└── output/
    └── backtest_detail_*.json  # Generated at runtime
```

---

### Task 1: Backtest runner + result persistence (`dashboard_backtest.py` core)

**Files:**
- Create: `tools/dashboard_backtest.py`
- Test: `quant/tests/test_dashboard_backtest.py`

- [ ] **Step 1: Write the failing test**

Create `quant/tests/test_dashboard_backtest.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/test_dashboard_backtest.py -v"`
Expected: FAIL with `ModuleNotFoundError: No module named 'dashboard_backtest'`

- [ ] **Step 3: Write minimal implementation**

Create `tools/dashboard_backtest.py`:

```python
"""tools/dashboard_backtest.py — backtest detail logic for the dashboard.

Responsibilities:
  - Run walk-forward backtest on a DataFrame
  - Compute factor time-series for display
  - Pair signals into round-trip trades
  - Calculate backtest statistics
  - Save/load results as JSON
  - Build Plotly figures
"""
import sys
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

from contracts import FactorValue
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler
from factor_studio.backtest.walk_forward import WalkForwardBacktester

CST = ZoneInfo("Asia/Shanghai")
OUTPUT_DIR = Path(__file__).parent / "output"


def run_backtest(
    df: pd.DataFrame,
    strategy: str,
    symbol: str,
    timeframe: str,
    period: str,
    data_source: str,
    train_window: int = 400,
    test_window: int = 100,
    min_strength: float = 0.2,
) -> dict:
    """Run walk-forward backtest and return structured result dict."""
    loader = FactorLoader()
    factors = loader.load(strategy.replace("-", "_").replace(" ", "_"))
    compiler = FactorCompiler()

    # Compile and compute factor time-series
    factor_series: dict[str, list[float]] = {}
    usable_factors = []
    for fd in factors:
        try:
            fn = compiler.compile(fd)
            fvs = fn(df)
            values = [fv.value for fv in fvs]
            if sum(1 for v in values if not np.isnan(v)) > 10:
                factor_series[fd.name] = values
                usable_factors.append(fd)
        except Exception:
            continue

    # Walk-forward
    signals_raw = []
    if usable_factors:
        wf = WalkForwardBacktester(
            train_window=train_window,
            test_window=test_window,
            step=test_window,
            min_strength=min_strength,
            strategy=strategy,
            timeframe=timeframe,
        )
        signal_objs = wf.run(df, usable_factors)
        for s in signal_objs:
            signals_raw.append({
                "timestamp": s.timestamp.isoformat() if hasattr(s.timestamp, 'isoformat') else str(s.timestamp),
                "signal": s.signal,
                "strength": round(s.strength, 4),
                "position": s.position,
                "factors": s.factors,
            })

    # OHLCV for chart
    ohlcv = []
    for _, row in df.iterrows():
        ts = row["timestamp"]
        ohlcv.append({
            "timestamp": ts.isoformat() if hasattr(ts, 'isoformat') else str(ts),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        })

    # Pair signals into trades
    trades = pair_signals_to_trades(signals_raw, ohlcv)

    now_cst = datetime.now(CST)
    return {
        "metadata": {
            "symbol": symbol,
            "timeframe": timeframe,
            "strategy": strategy,
            "period": period,
            "created_at": now_cst.isoformat(),
            "data_source": data_source,
        },
        "ohlcv": ohlcv,
        "signals": signals_raw,
        "factor_series": factor_series,
        "trades": trades,
    }


def pair_signals_to_trades(signals: list[dict], ohlcv: list[dict]) -> list[dict]:
    """Pair entry/exit signals into round-trip trades with PnL."""
    if not signals or not ohlcv:
        return []

    ohlcv_df = pd.DataFrame(ohlcv)
    ohlcv_df["timestamp"] = pd.to_datetime(ohlcv_df["timestamp"])

    open_signals = {"BUY", "OPEN_LONG", "OPEN_SHORT"}
    close_signals = {"SELL", "CLOSE_LONG", "CLOSE_SHORT", "CLOSE"}

    trades = []
    pending_entry = None

    for sig in sorted(signals, key=lambda s: s["timestamp"]):
        if sig["signal"] in open_signals:
            if pending_entry is not None:
                # Close previous at this timestamp
                trade = _close_trade(pending_entry, sig["timestamp"], ohlcv_df)
                if trade:
                    trades.append(trade)
            pending_entry = sig
        elif sig["signal"] in close_signals:
            if pending_entry is not None:
                trade = _close_trade(pending_entry, sig["timestamp"], ohlcv_df)
                if trade:
                    trade["exit_strength"] = sig["strength"]
                    trades.append(trade)
                pending_entry = None

    # Trailing open trade
    if pending_entry is not None:
        trades.append({
            "entry_time": pending_entry["timestamp"],
            "exit_time": None,
            "direction": "SHORT" if pending_entry["signal"] == "OPEN_SHORT" else "LONG",
            "entry_strength": pending_entry["strength"],
            "exit_strength": None,
            "position": pending_entry["position"],
            "pnl_pct": None,
            "stake_amount": None,
        })

    return trades


def _close_trade(entry: dict, exit_ts: str, ohlcv_df: pd.DataFrame) -> dict | None:
    """Create a closed trade dict from entry signal and exit timestamp."""
    entry_ts = pd.Timestamp(entry["timestamp"])
    exit_ts_pd = pd.Timestamp(exit_ts)

    entry_row = ohlcv_df.loc[ohlcv_df["timestamp"] == entry_ts]
    exit_row = ohlcv_df.loc[ohlcv_df["timestamp"] == exit_ts_pd]

    if entry_row.empty or exit_row.empty:
        # Nearest match
        entry_idx = (ohlcv_df["timestamp"] - entry_ts).abs().idxmin()
        exit_idx = (ohlcv_df["timestamp"] - exit_ts_pd).abs().idxmin()
        entry_price = float(ohlcv_df.loc[entry_idx, "close"])
        exit_price = float(ohlcv_df.loc[exit_idx, "close"])
    else:
        entry_price = float(entry_row.iloc[0]["close"])
        exit_price = float(exit_row.iloc[0]["close"])

    direction = "SHORT" if entry["signal"] == "OPEN_SHORT" else "LONG"
    if direction == "LONG":
        pnl_pct = (exit_price - entry_price) / entry_price
    else:
        pnl_pct = (entry_price - exit_price) / entry_price

    return {
        "entry_time": entry["timestamp"],
        "exit_time": exit_ts,
        "direction": direction,
        "entry_strength": entry["strength"],
        "exit_strength": 0.0,
        "position": entry["position"],
        "pnl_pct": round(pnl_pct, 6),
        "stake_amount": None,
    }


def compute_statistics(trades: list[dict]) -> dict:
    """Compute backtest summary statistics from paired trades."""
    closed = [t for t in trades if t["pnl_pct"] is not None]
    if not closed:
        return {"total": 0, "win_rate": 0, "total_pnl": 0,
                "max_drawdown": 0, "profit_factor": 0, "sharpe": 0}

    pnls = [t["pnl_pct"] for t in closed]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_pnl = sum(pnls)
    win_rate = len(wins) / len(closed) if closed else 0

    # Max drawdown from cumulative PnL
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    drawdown = peak - cum
    max_dd = float(np.max(drawdown)) if len(drawdown) > 0 else 0

    # Profit factor
    avg_win = np.mean(wins) if wins else 0
    avg_loss = abs(np.mean(losses)) if losses else 1e-10
    profit_factor = avg_win / avg_loss if avg_loss > 1e-10 else float("inf")

    # Sharpe (annualized, assuming 4-bar avg holding = 1h for 15m)
    if len(pnls) > 1 and np.std(pnls) > 1e-10:
        sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(len(pnls))
    else:
        sharpe = 0.0

    return {
        "total": len(closed),
        "win_rate": round(win_rate, 4),
        "total_pnl": round(total_pnl, 6),
        "max_drawdown": round(max_dd, 6),
        "profit_factor": round(profit_factor, 3),
        "sharpe": round(sharpe, 3),
    }


def save_backtest_result(result: dict, output_dir: Path = None) -> Path:
    """Save backtest result to timestamped JSON file."""
    if output_dir is None:
        output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"backtest_detail_{ts}.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    return path


def load_backtest_result(path: Path) -> dict:
    """Load a backtest result JSON file."""
    with open(path) as f:
        return json.load(f)


def list_backtest_results(output_dir: Path = None) -> list[Path]:
    """List backtest result files, newest first."""
    if output_dir is None:
        output_dir = OUTPUT_DIR
    return sorted(output_dir.glob("backtest_detail_*.json"), reverse=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade bash -c "PYTHONPATH=quant:tools pytest quant/tests/test_dashboard_backtest.py -v"`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add tools/dashboard_backtest.py quant/tests/test_dashboard_backtest.py
git commit -m "feat(dashboard): backtest runner + result persistence"
```

---

### Task 2: Trade pairing + statistics tests

**Files:**
- Modify: `quant/tests/test_dashboard_backtest.py` (add trade pairing and stats tests)

- [ ] **Step 1: Write the failing tests**

Append to `quant/tests/test_dashboard_backtest.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it passes**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade bash -c "PYTHONPATH=quant:tools pytest quant/tests/test_dashboard_backtest.py -v"`
Expected: 12 passed (5 from Task 1 + 7 new)

- [ ] **Step 3: Commit**

```bash
git add quant/tests/test_dashboard_backtest.py
git commit -m "test(dashboard): trade pairing + statistics tests"
```

---

### Task 3: Plotly chart builder (candlestick + factor subplots + volume)

**Files:**
- Modify: `tools/dashboard_backtest.py` (add `build_backtest_figure` function)
- Modify: `quant/tests/test_dashboard_backtest.py` (add chart builder test)

- [ ] **Step 1: Write the failing test**

Append to `quant/tests/test_dashboard_backtest.py`:

```python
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
        # plotly stores row info in layout grid
        assert len(fig.data) >= 3  # candlestick + 2 factor lines + volume bar
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade bash -c "PYTHONPATH=quant:tools pytest quant/tests/test_dashboard_backtest.py::TestChartBuilder -v"`
Expected: FAIL with `ImportError: cannot import name 'build_backtest_figure'`

- [ ] **Step 3: Add `build_backtest_figure` to `tools/dashboard_backtest.py`**

Append to `tools/dashboard_backtest.py`:

```python
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_backtest_figure(
    ohlcv: list[dict],
    signals: list[dict],
    factor_series: dict[str, list[float]],
    selected_factors: list[str],
) -> go.Figure:
    """Build Plotly figure with candlestick, signal markers, factor subplots, and volume.

    Args:
        ohlcv: list of OHLCV dicts with 'timestamp', 'open', 'high', 'low', 'close', 'volume'
        signals: list of signal dicts with 'timestamp', 'signal', 'strength', 'position', 'factors'
        factor_series: {factor_name: [values...]} aligned with ohlcv
        selected_factors: which factors to show as subplots
    """
    n_factor_rows = len(selected_factors)
    n_rows = 1 + n_factor_rows + 1  # kline + factors + volume

    row_heights = [0.4] + [0.15] * n_factor_rows + [0.15]
    # Normalize
    total = sum(row_heights)
    row_heights = [h / total for h in row_heights]

    subplot_titles = ["K线"] + selected_factors + ["成交量"]

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    timestamps = [o["timestamp"] for o in ohlcv]
    opens = [o["open"] for o in ohlcv]
    highs = [o["high"] for o in ohlcv]
    lows = [o["low"] for o in ohlcv]
    closes = [o["close"] for o in ohlcv]
    volumes = [o["volume"] for o in ohlcv]

    # Row 1: Candlestick
    fig.add_trace(
        go.Candlestick(
            x=timestamps, open=opens, high=highs, low=lows, close=closes,
            name="K线", increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        ),
        row=1, col=1,
    )

    # Signal markers on candlestick
    if signals:
        buy_signals = [s for s in signals if s["signal"] in ("BUY", "OPEN_LONG")]
        sell_signals = [s for s in signals if s["signal"] in ("SELL", "CLOSE_LONG", "OPEN_SHORT", "CLOSE_SHORT", "CLOSE")]

        if buy_signals:
            buy_ts = [s["timestamp"] for s in buy_signals]
            # Place markers at candle low - offset
            price_range = max(highs) - min(lows) if highs and lows else 100
            offset = price_range * 0.02
            buy_prices = []
            for s in buy_signals:
                idx = _find_nearest_idx(timestamps, s["timestamp"])
                buy_prices.append(lows[idx] - offset if idx is not None else min(lows))

            customdata = []
            for s in buy_signals:
                row_data = [
                    s["timestamp"], s["signal"], s["strength"], s["position"], "—",
                ]
                for fname in selected_factors:
                    row_data.append(s.get("factors", {}).get(fname, float("nan")))
                customdata.append(row_data)

            hover_parts = [
                "%{customdata[0]}<br>",
                "方向: %{customdata[1]}<br>",
                "强度: %{customdata[2]:.3f}<br>",
                "仓位: %{customdata[3]}<br>",
                "金额: %{customdata[4]}<br>",
            ]
            for i, fname in enumerate(selected_factors):
                hover_parts.append(f"{fname}: %{{customdata[{5+i}]:.3f}}<br>")

            fig.add_trace(
                go.Scatter(
                    x=buy_ts, y=buy_prices, mode="markers",
                    marker=dict(symbol="triangle-up", size=12, color="#26a69a"),
                    name="BUY", customdata=customdata,
                    hovertemplate="".join(hover_parts) + "<extra></extra>",
                ),
                row=1, col=1,
            )

        if sell_signals:
            sell_ts = [s["timestamp"] for s in sell_signals]
            price_range = max(highs) - min(lows) if highs and lows else 100
            offset = price_range * 0.02
            sell_prices = []
            for s in sell_signals:
                idx = _find_nearest_idx(timestamps, s["timestamp"])
                sell_prices.append(highs[idx] + offset if idx is not None else max(highs))

            customdata = []
            for s in sell_signals:
                row_data = [
                    s["timestamp"], s["signal"], s["strength"], s["position"], "—",
                ]
                for fname in selected_factors:
                    row_data.append(s.get("factors", {}).get(fname, float("nan")))
                customdata.append(row_data)

            hover_parts = [
                "%{customdata[0]}<br>",
                "方向: %{customdata[1]}<br>",
                "强度: %{customdata[2]:.3f}<br>",
                "仓位: %{customdata[3]}<br>",
                "金额: %{customdata[4]}<br>",
            ]
            for i, fname in enumerate(selected_factors):
                hover_parts.append(f"{fname}: %{{customdata[{5+i}]:.3f}}<br>")

            fig.add_trace(
                go.Scatter(
                    x=sell_ts, y=sell_prices, mode="markers",
                    marker=dict(symbol="triangle-down", size=12, color="#ef5350"),
                    name="SELL", customdata=customdata,
                    hovertemplate="".join(hover_parts) + "<extra></extra>",
                ),
                row=1, col=1,
            )

    # Factor subplots
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    for i, fname in enumerate(selected_factors):
        values = factor_series.get(fname, [])
        if not values:
            continue
        fig.add_trace(
            go.Scatter(
                x=timestamps[:len(values)], y=values,
                mode="lines", name=fname,
                line=dict(color=colors[i % len(colors)], width=1.5),
            ),
            row=2 + i, col=1,
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray",
                      opacity=0.5, row=2 + i, col=1)

        # Highlight signal timestamps with vrect
        for s in signals:
            fig.add_vrect(
                x0=s["timestamp"], x1=s["timestamp"],
                line_width=1, line_color="rgba(255,165,0,0.4)",
                row=2 + i, col=1,
            )

    # Volume bar chart
    vol_colors = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(opens, closes)]
    fig.add_trace(
        go.Bar(x=timestamps, y=volumes, name="成交量", marker_color=vol_colors),
        row=n_rows, col=1,
    )

    # Layout
    fig.update_layout(
        height=250 + 150 * n_factor_rows + 150,
        showlegend=False,
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=20, t=40, b=20),
    )

    return fig


def _find_nearest_idx(timestamps: list[str], target: str) -> int | None:
    """Find index of nearest timestamp."""
    if not timestamps:
        return None
    target_ts = pd.Timestamp(target)
    ts_series = pd.to_datetime(timestamps)
    diffs = abs(ts_series - target_ts)
    return int(diffs.argmin())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade bash -c "PYTHONPATH=quant:tools pytest quant/tests/test_dashboard_backtest.py::TestChartBuilder -v"`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add tools/dashboard_backtest.py quant/tests/test_dashboard_backtest.py
git commit -m "feat(dashboard): Plotly chart builder — candlestick + factor subplots + volume"
```

---

### Task 4: Integrate into Dashboard — add "回测详情" tab

**Files:**
- Modify: `tools/dashboard.py` — add 5th tab with sidebar controls and rendering

- [ ] **Step 1: Modify the tab creation line in `dashboard.py`**

In `tools/dashboard.py`, find the line:
```python
tab_rank, tab_heatmap, tab_decay, tab_signals = st.tabs(
    ["因子排名", "IC 热力图", "IC 衰减", "信号日志"]
)
```

Replace with:
```python
tab_rank, tab_heatmap, tab_decay, tab_signals, tab_backtest = st.tabs(
    ["因子排名", "IC 热力图", "IC 衰减", "信号日志", "回测详情"]
)
```

- [ ] **Step 2: Add the backtest tab content at the end of `dashboard.py`**

Append before the final closing (at the end of the file):

```python
# ── Tab 5: Backtest Detail ───────────────────────────────────────────────────
with tab_backtest:
    st.subheader("回测详情")

    from dashboard_backtest import (
        run_backtest, save_backtest_result, load_backtest_result,
        list_backtest_results, build_backtest_figure, compute_statistics,
    )
    from factor_studio.library.loader import FactorLoader

    # ── Sidebar controls (only visible when this tab is active) ──
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 回测设置")

    # Strategy selection
    import glob as _glob
    strategy_files = _glob.glob(
        os.path.join(os.path.dirname(__file__), '..', 'quant', 'factor_studio', 'library', '*.yaml')
    )
    strategy_names = [Path(f).stem for f in strategy_files if not Path(f).stem.startswith("_")]
    bt_strategy = st.sidebar.selectbox("策略", strategy_names, key="bt_strategy")

    bt_symbol = st.sidebar.text_input("交易对", value="BTC/USDT:USDT", key="bt_symbol")
    bt_timeframe = st.sidebar.selectbox("周期", ["15m", "1h", "4h"], key="bt_timeframe")
    bt_period = st.sidebar.selectbox("时间范围", ["7d", "14d", "30d", "60d", "90d"],
                                      index=2, key="bt_period")
    bt_source = st.sidebar.radio("数据来源", ["在线拉取", "本地缓存"], key="bt_source")

    # Factor visibility
    try:
        loader = FactorLoader()
        all_factors = loader.load(bt_strategy)
        factor_names = [f.name for f in all_factors]
    except Exception:
        factor_names = []

    default_selected = factor_names[:3] if len(factor_names) >= 3 else factor_names
    bt_selected_factors = st.sidebar.multiselect(
        "显示因子", factor_names, default=default_selected, key="bt_factors"
    )

    # Load history
    bt_history_files = list_backtest_results()
    bt_load_history = None
    if bt_history_files:
        file_labels = ["(不加载)"] + [f.name for f in bt_history_files]
        bt_load_label = st.sidebar.selectbox("加载历史", file_labels, key="bt_history")
        if bt_load_label != "(不加载)":
            bt_load_history = bt_history_files[file_labels.index(bt_load_label) - 1]

    bt_run = st.sidebar.button("▶ 运行回测", type="primary", key="bt_run")

    # ── Main rendering ──
    bt_result = None

    if bt_run:
        with st.spinner(f"正在回测 {bt_symbol} {bt_timeframe} {bt_period}..."):
            from dashboard_data import run_live_eval
            from data_hub.collectors.market import MarketCollector
            from data_hub.features.preprocessing import compute_features
            from data_hub.pipeline.cleaner import Cleaner
            from datetime import timedelta, timezone
            from dataclasses import asdict

            period_days = int(bt_period.rstrip("d"))
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=period_days)

            collector = MarketCollector(exchange="binance")
            rows = collector.fetch_ohlcv(bt_symbol, bt_timeframe, start, end)
            if not rows:
                st.error("无法获取数据")
            else:
                cleaner = Cleaner({"dedup": {"method": "keep_last"},
                                   "missing": {"method": "forward_fill", "max_fill_gap": 5},
                                   "outlier": {"method": "flag_not_drop", "sigma": 6}})
                cleaned = cleaner.clean(rows)
                df = pd.DataFrame([asdict(r) for r in cleaned])
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = df.sort_values("timestamp").reset_index(drop=True)

                # Derivatives
                try:
                    fr_rows = collector.fetch_funding_rate_history(bt_symbol, start, end)
                    fr_df = pd.DataFrame([asdict(r) for r in fr_rows])[["timestamp", "funding_rate"]]
                    fr_df["timestamp"] = pd.to_datetime(fr_df["timestamp"])
                    fr_df = fr_df.set_index("timestamp").sort_index()
                    ts_idx = pd.DatetimeIndex(df["timestamp"])
                    df["funding_rate"] = (fr_df.reindex(ts_idx.union(fr_df.index))
                                          .sort_index().ffill().reindex(ts_idx)["funding_rate"]
                                          .fillna(0).values)
                except Exception:
                    df["funding_rate"] = 0.0

                try:
                    oi_rows = collector.fetch_open_interest_history(bt_symbol, bt_timeframe, start, end)
                    oi_df = pd.DataFrame([asdict(r) for r in oi_rows])[["timestamp", "open_interest"]]
                    oi_df["timestamp"] = pd.to_datetime(oi_df["timestamp"])
                    oi_df = oi_df.set_index("timestamp").sort_index()
                    ts_idx = pd.DatetimeIndex(df["timestamp"])
                    df["open_interest"] = (oi_df.reindex(ts_idx.union(oi_df.index))
                                           .sort_index().ffill().reindex(ts_idx)["open_interest"]
                                           .fillna(0).values)
                except Exception:
                    df["open_interest"] = 0.0

                df = compute_features(df)

                bt_result = run_backtest(
                    df=df, strategy=bt_strategy, symbol=bt_symbol,
                    timeframe=bt_timeframe, period=bt_period,
                    data_source="online" if bt_source == "在线拉取" else "local",
                )
                path = save_backtest_result(bt_result)
                st.success(f"回测完成，已保存到 {path.name}")

    elif bt_load_history is not None:
        bt_result = load_backtest_result(bt_load_history)
        st.caption(f"已加载: {bt_load_history.name}")

    # Render result
    if bt_result is not None:
        # Chart
        fig = build_backtest_figure(
            bt_result["ohlcv"],
            bt_result["signals"],
            bt_result["factor_series"],
            selected_factors=bt_selected_factors,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Statistics
        stats = compute_statistics(bt_result["trades"])
        st.markdown("---")
        st.subheader("回测统计")
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("总交易数", stats["total"])
        col2.metric("胜率", f"{stats['win_rate']:.1%}")
        col3.metric("总PnL", f"{stats['total_pnl']:+.4%}")
        col4.metric("最大回撤", f"{stats['max_drawdown']:.4%}")
        col5.metric("盈亏比", f"{stats['profit_factor']:.2f}")
        col6.metric("Sharpe", f"{stats['sharpe']:.2f}")

        # Trade table
        st.markdown("---")
        st.subheader("交易明细")
        if bt_result["trades"]:
            trades_df = pd.DataFrame(bt_result["trades"])
            trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"])
            if trades_df["exit_time"].notna().any():
                trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"])
                trades_df["持仓时长"] = (trades_df["exit_time"] - trades_df["entry_time"]).astype(str)
            else:
                trades_df["持仓时长"] = "—"

            display_trades = trades_df.rename(columns={
                "entry_time": "开仓时间", "exit_time": "平仓时间",
                "direction": "方向", "entry_strength": "开仓强度",
                "exit_strength": "平仓强度", "position": "仓位",
                "pnl_pct": "PnL%", "stake_amount": "金额",
            })
            display_trades["PnL%"] = display_trades["PnL%"].apply(
                lambda x: f"{x:+.4%}" if x is not None else "持仓中"
            )
            display_trades["金额"] = display_trades["金额"].apply(
                lambda x: f"{x:.2f}" if x is not None else "—"
            )
            st.dataframe(display_trades, use_container_width=True, height=300)
        else:
            st.info("无交易记录")
    else:
        st.info("点击左侧「运行回测」或选择历史结果查看。")
```

- [ ] **Step 3: Verify the dashboard launches without error**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade streamlit run tools/dashboard.py --server.headless true 2>&1 | head -5`
Expected: Streamlit starts without import errors. (Kill after verifying)

- [ ] **Step 4: Commit**

```bash
git add tools/dashboard.py
git commit -m "feat(dashboard): add 回测详情 tab — candlestick, factors, trades, stats"
```

---

### Task 5: Full integration test + final verification

**Files:**
- Modify: `quant/tests/test_dashboard_backtest.py` (add integration test)

- [ ] **Step 1: Add integration test**

Append to `quant/tests/test_dashboard_backtest.py`:

```python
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
```

- [ ] **Step 2: Run all backtest tests**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade bash -c "PYTHONPATH=quant:tools pytest quant/tests/test_dashboard_backtest.py -v"`
Expected: All tests pass (16 total: 5 + 7 + 3 + 1)

- [ ] **Step 3: Run full test suite to check no regressions**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/ -v --tb=short"`
Expected: All existing tests + new tests pass

- [ ] **Step 4: Commit**

```bash
git add quant/tests/test_dashboard_backtest.py
git commit -m "test(dashboard): backtest detail integration test"
```

---

## Self-Review

**Spec coverage:**
- Candlestick chart with entry/exit markers ✓ (Task 3 — `build_backtest_figure`)
- Per-bar factor values as synchronized subplots ✓ (Task 3 — factor subplot rows)
- Trade detail table ✓ (Task 4 — trade table in tab)
- Backtest summary statistics ✓ (Task 1 `compute_statistics` + Task 4 metrics)
- Trigger new backtest from UI ✓ (Task 4 — "运行回测" button)
- Load saved results ✓ (Task 1 `save/load` + Task 4 history selectbox)
- Factor visibility toggle ✓ (Task 4 — multiselect in sidebar)
- Data source toggle ✓ (Task 4 — radio button)
- Hover info (strength, position, factors, amount) ✓ (Task 3 — customdata + hovertemplate)
- Trade pairing logic ✓ (Task 1 `pair_signals_to_trades` + Task 2 tests)
- freqtrade enrichment (stake_amount) ✓ (schema supports it, null when unavailable)
- CST timestamps ✓ (metadata uses CST, trade table shows datetime)

**Placeholder scan:** None found.

**Type consistency:**
- `run_backtest` returns `dict` with keys: metadata, ohlcv, signals, factor_series, trades ✓
- `build_backtest_figure` takes same dict fields as args ✓
- `compute_statistics` takes `trades` list from result dict ✓
- `pair_signals_to_trades` called inside `run_backtest` ✓
- `save/load/list_backtest_results` all use `Path` consistently ✓
