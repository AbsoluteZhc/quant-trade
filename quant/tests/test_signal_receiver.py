"""tests/test_signal_receiver.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import json
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from contracts import Signal


def test_signal_jsonl_roundtrip():
    """Signal → JSON → file → read back."""
    s = Signal(
        timestamp=datetime.now(timezone.utc),
        symbol="BTC/USDT",
        signal="BUY",
        strength=0.75,
        position=1.0,
        strategy="test",
        factors={"f_test": 0.5},
        stop_loss=58000.0,
    )
    d = s.to_json()

    with tempfile.TemporaryDirectory() as tmpdir:
        signal_file = Path(tmpdir) / "signal.jsonl"
        ready_file = Path(tmpdir) / "signal.ready"

        with open(signal_file, "w") as f:
            f.write(json.dumps(d) + "\n")
        ready_file.touch()

        assert ready_file.exists()
        with open(signal_file) as f:
            for line in f:
                loaded = json.loads(line)
                assert loaded["signal_id"] == s.signal_id
                assert loaded["stop_loss"] == 58000.0
                assert "entry_price" not in loaded


def test_signal_receiver_populates_entry_signal_from_jsonl():
    """Strategy reads JSONL and marks the matching bar with enter_signal=1."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from trading.strategies.signal_receiver import SignalReceiver
    import json, tempfile
    import pandas as pd
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        signal_file = Path(tmpdir) / "signal.jsonl"
        signal_file.parent.mkdir(parents=True, exist_ok=True)
        ts = "2026-04-15T10:00:00+00:00"
        signal_file.write_text(json.dumps({
            "signal_id": "test-1", "timestamp": ts, "symbol": "BTC/USDT",
            "signal": "BUY", "strength": 0.8, "position": 1.0,
            "strategy": "t", "factors": {}, "metadata": {"timeframe": "15m"},
        }) + "\n")

        strategy = SignalReceiver.__new__(SignalReceiver)
        strategy._signals_by_ts = {}
        strategy._loaded = False
        strategy.signal_file = signal_file
        strategy.ready_file = signal_file.parent / "signal.ready"

        df = pd.DataFrame({
            "date": pd.to_datetime(
                ["2026-04-15T09:45:00", "2026-04-15T10:00:00", "2026-04-15T10:15:00"],
                utc=True),
            "open": [1, 1, 1], "high": [1, 1, 1], "low": [1, 1, 1],
            "close": [1, 1, 1], "volume": [1, 1, 1],
        })
        out = strategy.populate_indicators(df, {"pair": "BTC/USDT"})
        assert list(out["enter_signal"]) == [0, 1, 0]
        assert list(out["enter_short_signal"]) == [0, 0, 0]


def test_signal_receiver_futures_open_short():
    """OPEN_SHORT signal routes to enter_short_signal column."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from trading.strategies.signal_receiver import SignalReceiver
    import json, tempfile
    import pandas as pd
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        signal_file = Path(tmpdir) / "signal.jsonl"
        ts = "2026-04-15T10:00:00+00:00"
        signal_file.write_text(json.dumps({
            "signal_id": "test-2", "timestamp": ts, "symbol": "BTC/USDT:USDT",
            "signal": "OPEN_SHORT", "strength": 0.75, "position": -1.0,
            "strategy": "t", "factors": {}, "metadata": {"timeframe": "15m"},
        }) + "\n")

        strategy = SignalReceiver.__new__(SignalReceiver)
        strategy._signals_by_ts = {}
        strategy._loaded = False
        strategy.signal_file = signal_file
        strategy.ready_file = signal_file.parent / "signal.ready"

        df = pd.DataFrame({
            "date": pd.to_datetime(
                ["2026-04-15T09:45:00", "2026-04-15T10:00:00", "2026-04-15T10:15:00"],
                utc=True),
            "open": [1, 1, 1], "high": [1, 1, 1], "low": [1, 1, 1],
            "close": [1, 1, 1], "volume": [1, 1, 1],
        })
        out = strategy.populate_indicators(df, {"pair": "BTC/USDT:USDT"})
        assert list(out["enter_signal"]) == [0, 0, 0]
        assert list(out["enter_short_signal"]) == [0, 1, 0]


def test_signal_receiver_futures_close_short():
    """CLOSE_SHORT signal routes to exit_short_signal column."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from trading.strategies.signal_receiver import SignalReceiver
    import json, tempfile
    import pandas as pd
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        signal_file = Path(tmpdir) / "signal.jsonl"
        ts = "2026-04-15T10:00:00+00:00"
        signal_file.write_text(json.dumps({
            "signal_id": "test-3", "timestamp": ts, "symbol": "BTC/USDT:USDT",
            "signal": "CLOSE_SHORT", "strength": 0.7, "position": 0.0,
            "strategy": "t", "factors": {}, "metadata": {"timeframe": "15m"},
        }) + "\n")

        strategy = SignalReceiver.__new__(SignalReceiver)
        strategy._signals_by_ts = {}
        strategy._loaded = False
        strategy.signal_file = signal_file
        strategy.ready_file = signal_file.parent / "signal.ready"

        df = pd.DataFrame({
            "date": pd.to_datetime(
                ["2026-04-15T09:45:00", "2026-04-15T10:00:00", "2026-04-15T10:15:00"],
                utc=True),
            "open": [1, 1, 1], "high": [1, 1, 1], "low": [1, 1, 1],
            "close": [1, 1, 1], "volume": [1, 1, 1],
        })
        out = strategy.populate_indicators(df, {"pair": "BTC/USDT:USDT"})
        assert list(out["exit_short_signal"]) == [0, 1, 0]
        assert list(out["exit_signal"]) == [0, 0, 0]
