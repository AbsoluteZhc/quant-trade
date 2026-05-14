"""tests/test_generator.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from datetime import datetime, timezone, timedelta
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


def _make_fvs(strengths: list[float], factor_name="f_test") -> list[FactorValue]:
    """Create FactorValues that produce given weighted strengths (single factor, weight=1.0)."""
    base = datetime(2026, 5, 1, tzinfo=timezone.utc)
    return [
        FactorValue(timestamp=base + timedelta(hours=i), symbol="BTC/USDT:USDT",
                    factor_name=factor_name, value=s)
        for i, s in enumerate(strengths)
    ]


class TestFuturesMode:
    def test_flat_to_long(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        signals = gen.generate(_make_fvs([0.3]), strategy="test")
        assert len(signals) == 1
        assert signals[0].signal == "OPEN_LONG"
        assert signals[0].position == 1.0
        assert gen.position == "LONG"

    def test_long_stays_long(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        signals = gen.generate(_make_fvs([0.3, 0.25, 0.15]), strategy="test")
        assert len(signals) == 1
        assert signals[0].signal == "OPEN_LONG"
        assert gen.position == "LONG"

    def test_long_to_flat(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        signals = gen.generate(_make_fvs([0.3, 0.05]), strategy="test")
        assert len(signals) == 2
        assert signals[0].signal == "OPEN_LONG"
        assert signals[1].signal == "CLOSE_LONG"
        assert signals[1].position == 0.0
        assert gen.position == "FLAT"

    def test_flat_to_short(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        signals = gen.generate(_make_fvs([-0.3]), strategy="test")
        assert len(signals) == 1
        assert signals[0].signal == "OPEN_SHORT"
        assert signals[0].position == 1.0
        assert gen.position == "SHORT"

    def test_short_to_flat(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        signals = gen.generate(_make_fvs([-0.3, -0.05]), strategy="test")
        assert len(signals) == 2
        assert signals[0].signal == "OPEN_SHORT"
        assert signals[1].signal == "CLOSE_SHORT"
        assert signals[1].position == 0.0
        assert gen.position == "FLAT"

    def test_long_to_short_reversal(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        signals = gen.generate(_make_fvs([0.3, -0.3]), strategy="test")
        assert len(signals) == 3
        assert signals[0].signal == "OPEN_LONG"
        assert signals[1].signal == "CLOSE_LONG"
        assert signals[2].signal == "OPEN_SHORT"
        assert gen.position == "SHORT"

    def test_short_to_long_reversal(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        signals = gen.generate(_make_fvs([-0.3, 0.3]), strategy="test")
        assert len(signals) == 3
        assert signals[0].signal == "OPEN_SHORT"
        assert signals[1].signal == "CLOSE_SHORT"
        assert signals[2].signal == "OPEN_LONG"
        assert gen.position == "LONG"

    def test_spot_mode_unchanged(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="spot")
        signals = gen.generate(_make_fvs([0.3, 0.4, -0.3]), strategy="test")
        assert all(s.signal in ("BUY", "SELL") for s in signals)
        assert len(signals) == 3

    def test_reset_clears_state(self):
        gen = SignalGenerator(weights={"f_test": 1.0}, min_strength=0.2, mode="futures", exit_threshold=0.1)
        gen.generate(_make_fvs([0.3]), strategy="test")
        assert gen.position == "LONG"
        gen.reset()
        assert gen.position == "FLAT"
