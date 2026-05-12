"""tests/test_store.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
import tempfile
from datetime import datetime, timedelta
from data_hub.pipeline.store import DuckDBStore
from tests.test_cleaner import make_row


@pytest.fixture
def store():
    with tempfile.TemporaryDirectory() as tmpdir:
        s = DuckDBStore(data_dir=tmpdir)
        yield s


def test_write_and_read_ohlcv(store):
    rows = [make_row(i, 50000 + i * 100) for i in range(10)]
    store.write_ohlcv(rows, "BTC/USDT", "1h", datetime(2026, 5, 12))
    start = rows[0].timestamp
    end = rows[-1].timestamp
    result = store.read_ohlcv("BTC/USDT", "1h", start, end)
    assert len(result) == 10
    assert result[0].close == 50000
    assert result[-1].close == 50900


def test_date_partitioned_files(store):
    """Verify data is stored in date-partitioned Parquet structure."""
    rows = [make_row(0, 50000)]
    store.write_ohlcv(rows, "BTC/USDT", "1h", datetime(2026, 5, 12))
    path = os.path.join(store.data_dir, "BTC_USDT", "1h", "2026-05-12.parquet")
    assert os.path.exists(path), f"Expected {path} to exist"
