"""tests/test_risk_gate.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from datetime import datetime
from risk_gate.gate import RiskGate
from contracts import Signal


@pytest.fixture
def gate():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'risk', 'default.yaml')
    return RiskGate(config_path=config_path)


def make_signal(strength=0.8, symbol="BTC/USDT", signal="BUY"):
    return Signal(
        timestamp=datetime.utcnow(), symbol=symbol, signal=signal,
        strength=strength, position=1.0, strategy="test",
    )


def test_passes_valid_signal(gate):
    s = make_signal(strength=0.75)
    result = gate.check(s)
    assert result.passed


def test_rejects_weak_signal(gate):
    s = make_signal(strength=0.3)
    result = gate.check(s)
    assert not result.passed
    assert "strength" in result.reason.lower()


def test_rejects_blacklisted_symbol(gate):
    gate.config["signal_filters"]["blacklist"] = ["LUNA/USDT"]
    s = make_signal(symbol="LUNA/USDT")
    result = gate.check(s)
    assert not result.passed


def test_layer0_fail_closed(gate):
    """If gate state is corrupted, signals are rejected."""
    gate._healthy = False
    s = make_signal()
    result = gate.check(s)
    assert not result.passed
