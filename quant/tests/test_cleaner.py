"""tests/test_cleaner.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from datetime import datetime, timedelta
from data_hub.pipeline.cleaner import Cleaner
from contracts import OHLCVRow


def make_row(ts_offset_hours: int, close: float, volume: float = 100.0) -> OHLCVRow:
    ts = datetime(2026, 5, 12, 0, 0, 0) + timedelta(hours=ts_offset_hours)
    return OHLCVRow(
        timestamp=ts, symbol="BTC/USDT", exchange="test",
        timeframe="1h", open=close * 0.99, high=close * 1.01,
        low=close * 0.98, close=close, volume=volume,
    )


class TestCleaner:
    def test_dedup_keeps_last(self):
        """Duplicate timestamps → keep last entry."""
        cleaner = Cleaner({"dedup": {"method": "keep_last"}})
        rows = [make_row(0, 50000), make_row(0, 51000)]
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 1
        assert cleaned[0].close == 51000

    def test_forward_fill_single_gap(self):
        """Single missing candle → forward fill price."""
        cleaner = Cleaner({"missing": {"method": "forward_fill", "max_fill_gap": 5}})
        rows = [make_row(0, 50000), make_row(2, 52000)]  # hour 1 missing
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 3
        assert cleaned[1].close == 50000  # filled from prior

    def test_forward_fill_respects_max_gap(self):
        """Gap exceeding max_fill_gap → leave empty."""
        cleaner = Cleaner({"missing": {"method": "forward_fill", "max_fill_gap": 2}})
        rows = [make_row(0, 50000), make_row(5, 52000)]  # 4 hours gap
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 2  # gap too large, not filled

    def test_outlier_flag_not_drop(self):
        """Extreme value is flagged, NOT dropped."""
        cleaner = Cleaner({"outlier": {"method": "flag_not_drop", "sigma": 6}})
        rows = [make_row(i, 50000) for i in range(100)] + [make_row(100, 999999)]
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 101  # all preserved
        assert cleaned[-1].close == 999999
