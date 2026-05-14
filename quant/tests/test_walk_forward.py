"""test_walk_forward.py — walk-forward backtester + historical JSONL writer."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from contracts import FactorDefinition
from factor_studio.backtest.walk_forward import WalkForwardBacktester
from factor_studio.backtest.replay_writer import write_signals_jsonl


def _synth_frame(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    base = datetime(2026, 1, 1)
    close = 100 + np.cumsum(rng.standard_normal(n) * 0.5)
    return pd.DataFrame({
        "timestamp": [base + timedelta(minutes=15 * i) for i in range(n)],
        "symbol": ["BTC/USDT"] * n,
        "open": close - 0.1,
        "high": close + 0.3,
        "low": close - 0.3,
        "close": close,
        "volume": rng.integers(100, 500, n).astype(float),
        "funding_rate": rng.standard_normal(n) * 0.0005,
        "open_interest": rng.integers(1_000_000, 2_000_000, n).astype(float),
        "returns_20": pd.Series(close).pct_change(20).values,
        "volume_ratio": rng.uniform(0.8, 1.2, n),
        "volatility_20": rng.uniform(0.01, 0.03, n),
        "volatility_50": rng.uniform(0.01, 0.03, n),
    })


def test_walk_forward_produces_signals_without_lookahead():
    df = _synth_frame(n=1200, seed=7)
    factors = [
        FactorDefinition(name="f_momentum_20", economic_rationale="m",
                         formula="returns_20", params={}, category="momentum"),
        FactorDefinition(name="f_volatility_regime", economic_rationale="v",
                         formula="volatility_20 / volatility_50 - 1",
                         params={}, category="volatility"),
    ]
    wf = WalkForwardBacktester(
        train_window=400, test_window=100, step=100, min_strength=0.1,
        strategy="pump_coin_detector", timeframe="15m",
    )
    signals = wf.run(df, factors)
    assert len(signals) > 0
    # Signals must fall inside test windows only (never inside training)
    # A signal at bar i means factor values computed from bar i's features;
    # those features may look backward to i-50 (rolling_std(50)) but must not
    # use any IC weight learned from bar >= i.
    for s in signals:
        ts = s.timestamp
        # Each test window starts at train_window and advances by step
        # Accept any signal in [400, n).
        assert ts >= df["timestamp"].iloc[400]


def test_replay_writer_emits_valid_jsonl_plus_ready_flag(tmp_path):
    df = _synth_frame(n=800, seed=11)
    factors = [FactorDefinition(name="f_momentum_20", economic_rationale="m",
                                 formula="returns_20", params={}, category="momentum")]
    wf = WalkForwardBacktester(train_window=300, test_window=100, step=100,
                                 min_strength=0.05, strategy="pump_coin_detector",
                                 timeframe="15m")
    signals = wf.run(df, factors)
    out_path, ready_path = write_signals_jsonl(signals, tmp_path)

    assert out_path.exists()
    assert ready_path.exists()
    # filename is timestamped: signals_YYYYMMDD_HHMMSS.jsonl
    assert out_path.name.startswith("signals_") and out_path.suffix == ".jsonl"
    lines = out_path.read_text().splitlines()
    assert len(lines) == len(signals)
    for line in lines:
        obj = json.loads(line)
        assert "signal_id" in obj
        assert obj["signal"] in ("BUY", "SELL", "CLOSE")
        assert 0 <= obj["strength"] <= 1


def test_walk_forward_skips_window_with_nan_ic():
    """Windows where IC is NaN (flat factor) should not emit signals with inf weights."""
    df = _synth_frame(n=800, seed=0)
    df["constant_factor_src"] = 0.0  # constant column → NaN correlation
    factors = [FactorDefinition(name="f_flat", economic_rationale="flat",
                                 formula="constant_factor_src", params={},
                                 category="momentum")]
    wf = WalkForwardBacktester(train_window=300, test_window=100, step=100,
                                 min_strength=0.1, strategy="s", timeframe="15m")
    signals = wf.run(df, factors)
    # Flat factor → IC undefined → compute_ic raises → no weight → no signals
    assert len(signals) == 0


def test_walk_forward_futures_mode_cross_window_state():
    """In futures mode, position state persists across test windows."""
    import numpy as np
    import pandas as pd
    from datetime import datetime, timedelta
    from contracts import FactorDefinition
    from data_hub.features.preprocessing import compute_features
    from factor_studio.backtest.walk_forward import WalkForwardBacktester

    rng = np.random.default_rng(99)
    n = 700
    base = datetime(2026, 4, 1)
    close = 90000 + np.cumsum(rng.standard_normal(n) * 50)

    df = pd.DataFrame({
        "timestamp": [base + timedelta(minutes=15 * i) for i in range(n)],
        "symbol": ["BTC/USDT:USDT"] * n,
        "open": close - 20,
        "high": close + 50,
        "low": close - 50,
        "close": close,
        "volume": rng.integers(100, 500, n).astype(float),
        "funding_rate": np.zeros(n),
        "open_interest": np.ones(n) * 100000,
    })
    df = compute_features(df)

    factors = [FactorDefinition(
        name="f_momentum_20", economic_rationale="test",
        formula="returns_20", params={"window": 20}, category="momentum",
    )]

    bt = WalkForwardBacktester(
        train_window=400, test_window=100, step=100,
        min_strength=0.01, strategy="test", timeframe="15m",
        mode="futures",
    )
    signals = bt.run(df, factors)

    open_long_count = sum(1 for s in signals if s.signal == "OPEN_LONG")
    close_long_count = sum(1 for s in signals if s.signal == "CLOSE_LONG")
    # State persists: opens <= closes + 1 (one might still be open at end)
    assert open_long_count <= close_long_count + 1
    # Should have futures signals, not BUY/SELL
    signal_types = set(s.signal for s in signals)
    assert "BUY" not in signal_types
    assert "SELL" not in signal_types
