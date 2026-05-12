"""tests/test_alpha_adapter.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from adapters.alpha_klines import AlphaKlinesAdapter


def test_adapt_standard_format():
    """Test with your script's expected output format."""
    raw = [
        {
            "open_time": 1765000000000,
            "open": 1.50,
            "high": 1.80,
            "low": 1.45,
            "close": 1.72,
            "volume": 45000.0,
        },
    ]
    adapter = AlphaKlinesAdapter()
    rows = adapter.adapt(raw, "TOKEN/USDT", "5m")
    assert len(rows) == 1
    r = rows[0]
    assert r.symbol == "TOKEN/USDT"
    assert r.exchange == "binance_alpha"
    assert r.close == 1.72
    assert r.volume == 45000.0
    import pandas as pd
    expected_ts = pd.Timestamp(1765000000000, unit="ms").to_pydatetime()
    assert r.timestamp == expected_ts
    errors = r.validate()
    assert len(errors) == 0


def test_adapt_skips_bad_rows():
    raw = [
        {"open_time": 1765000000000, "bad_field": 1.0},  # missing fields
        {
            "open_time": 1765100000000,
            "open": 2.0, "high": 2.5, "low": 1.8, "close": 2.3, "volume": 1000.0,
        },
    ]
    adapter = AlphaKlinesAdapter()
    rows = adapter.adapt(raw, "TOKEN/USDT")
    assert len(rows) == 1  # bad row skipped
