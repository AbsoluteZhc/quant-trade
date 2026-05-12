"""tests/test_generator.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from datetime import datetime
from factor_studio.signal.generator import SignalGenerator
from contracts import Signal, FactorValue


@pytest.fixture
def sample_factor_values():
    base = datetime(2026, 5, 12)
    symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    factor_names = ["f_momentum_20", "f_funding_pressure", "f_volume_climax"]
    values = []
    for sym in symbols:
        for fn in factor_names:
            values.append(FactorValue(
                timestamp=base, symbol=sym, factor_name=fn,
                value=0.5 if fn == "f_momentum_20" else 0.3,
            ))
    return values


def test_generate_signals(sample_factor_values):
    weights = {"f_momentum_20": 0.5, "f_funding_pressure": 0.3, "f_volume_climax": 0.2}
    gen = SignalGenerator(weights=weights, min_strength=0.0)
    signals = gen.generate(sample_factor_values, strategy="test")
    assert len(signals) > 0
    assert all(isinstance(s, Signal) for s in signals)
    assert all(0 <= s.strength <= 1 for s in signals)


def test_signal_has_required_fields(sample_factor_values):
    gen = SignalGenerator(weights={"f_momentum_20": 1.0}, min_strength=0.0)
    signals = gen.generate(sample_factor_values, strategy="test")
    s = signals[0]
    assert s.signal_id
    assert s.timestamp
    assert s.symbol
    assert s.strategy == "test"
