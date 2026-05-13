"""test_derivatives_pipeline.py — funding rate + OI history, write/read."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from datetime import datetime, timedelta, timezone
from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.store import DuckDBStore
from contracts import DerivativesRow


@pytest.mark.slow
def test_fetch_funding_rate_history_returns_series():
    c = MarketCollector(exchange="binance")
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=3)
    rows = c.fetch_funding_rate_history("BTC/USDT:USDT", start, end)
    assert len(rows) >= 3
    assert all(isinstance(r, DerivativesRow) for r in rows)
    assert all(start <= r.timestamp.replace(tzinfo=timezone.utc) <= end for r in rows)
    ts = [r.timestamp for r in rows]
    assert ts == sorted(ts)


@pytest.mark.slow
def test_fetch_open_interest_history_returns_series():
    c = MarketCollector(exchange="binance")
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=12)
    rows = c.fetch_open_interest_history("BTC/USDT:USDT", "1h", start, end)
    assert len(rows) >= 6
    assert all(r.open_interest > 0 for r in rows)


def test_store_write_read_derivatives(tmp_path):
    store = DuckDBStore(data_dir=str(tmp_path))
    base = datetime(2026, 5, 12)
    rows = [
        DerivativesRow(
            timestamp=base + timedelta(hours=i),
            symbol="BTC/USDT:USDT",
            exchange="binance",
            funding_rate=0.0001 * i,
            open_interest=100000.0 + i,
        )
        for i in range(10)
    ]
    store.write_derivatives(rows, symbol="BTC/USDT:USDT", date=base)
    got = store.read_derivatives(
        "BTC/USDT:USDT", base, base + timedelta(hours=10)
    )
    assert len(got) == 10
    assert got[0].funding_rate == 0.0
    assert got[-1].open_interest == 100009.0


def test_store_read_derivatives_empty_returns_empty_list(tmp_path):
    store = DuckDBStore(data_dir=str(tmp_path))
    base = datetime(2026, 5, 12)
    assert store.read_derivatives("BTC/USDT:USDT", base, base + timedelta(days=1)) == []
