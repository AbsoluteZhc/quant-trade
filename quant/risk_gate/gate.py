"""risk_gate/gate.py"""
import copy
import os
import yaml
from dataclasses import dataclass
from datetime import datetime, timedelta
from contracts import Signal


@dataclass
class GateResult:
    passed: bool
    reason: str = ""
    signal_id: str = ""


class RiskGate:
    """Layer 2.5 — Independent risk firewall.

    Layer 0 (structural, hardcoded):
      1. This is an independent process (instantiated separately from Factor Studio and Freqtrade)
      2. If _healthy is False, ALL signals are rejected (fail-closed)

    Layer 1 (configurable): All trading thresholds from YAML.
    Layer 2 (anomaly detection): All optional, all toggleable.
    """

    def __init__(self, config_path: str):
        config_path = os.path.abspath(config_path)
        with open(config_path) as f:
            self.config = copy.deepcopy(yaml.safe_load(f))
        self._healthy = True
        self._last_signal_time: dict[str, datetime] = {}

    def check(self, signal: Signal) -> GateResult:
        # Layer 0: Structural safety
        if not self._healthy:
            return GateResult(False, "Risk Gate unhealthy — fail-closed", signal.signal_id)

        now = datetime.utcnow()

        # Layer 1: Configurable rules
        filters = self.config["signal_filters"]

        # Signal strength
        if signal.strength < filters["min_strength"]:
            return GateResult(False,
                f"Signal strength {signal.strength:.2f} below minimum {filters['min_strength']}",
                signal.signal_id)

        # Blacklist
        if signal.symbol in filters.get("blacklist", []):
            return GateResult(False,
                f"Symbol {signal.symbol} is blacklisted", signal.signal_id)

        # Cooldown (per symbol + direction)
        key = f"{signal.symbol}:{signal.signal}"
        if key in self._last_signal_time:
            elapsed = (now - self._last_signal_time[key]).total_seconds()
            if elapsed < filters["cooldown_seconds"]:
                return GateResult(False,
                    f"Cooldown active: {elapsed:.0f}s elapsed, need {filters['cooldown_seconds']}s",
                    signal.signal_id)

        # Layer 2: Anomaly detection (all optional, default off)

        # Pass
        self._last_signal_time[key] = now
        return GateResult(True, "PASS", signal.signal_id)
