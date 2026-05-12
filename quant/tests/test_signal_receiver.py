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

    tmpdir = tempfile.mkdtemp()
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
