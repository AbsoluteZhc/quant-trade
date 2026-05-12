"""tests/test_market_collector.py"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from datetime import datetime, timedelta
from data_hub.collectors.market import MarketCollector
from contracts import OHLCVRow, DerivativesRow


@pytest.fixture
def collector():
    return MarketCollector(exchange="binance")


def test_fetch_ohlcv(collector):
    """Fetch BTC/USDT 1h OHLCV — should return non-empty list of valid rows."""
    end = datetime.utcnow()
    start = end - timedelta(hours=24)
    rows = collector.fetch_ohlcv("BTC/USDT", "1h", start, end)
    assert len(rows) > 0, "Should return at least one candle"
    assert all(isinstance(r, OHLCVRow) for r in rows)
    errors = []
    for r in rows:
        errors.extend(r.validate())
    assert len(errors) == 0, f"Validation errors: {errors}"


def test_fetch_derivatives(collector):
    """Fetch BTC/USDT funding rate and OI."""
    rows = collector.fetch_derivatives("BTC/USDT:USDT")
    assert len(rows) > 0
    assert all(isinstance(r, DerivativesRow) for r in rows)
    assert all(-0.1 <= r.funding_rate <= 0.1 for r in rows), "Funding rate extreme"


def test_fetch_netflow(collector):
    """Netflow is derived from exchange flow data or approximated."""
    end = datetime.utcnow()
    start = end - timedelta(hours=24)
    rows = collector.fetch_netflow("BTC/USDT", start, end)
    # Netflow may return empty if exchange doesn't support it
    if len(rows) > 0:
        assert all(abs(r.inflow - r.outflow - r.netflow) < 0.01 for r in rows)
