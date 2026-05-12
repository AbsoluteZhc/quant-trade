"""trading/strategies/signal_receiver.py — Freqtrade strategy that reads external signals"""
from pathlib import Path
import json


class SignalReceiver:
    """Reads signals from file, executes trades. All logic in factors, not here.

    Note: Inherits from freqtrade IStrategy in live use. Defined as standalone
    class here so the file can be imported and tested without freqtrade installed.
    """

    timeframe = "15m"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True

    stoploss = -0.10
    trailing_stop = True
    trailing_stop_positive = 0.02
    trailing_stop_positive_offset = 0.04

    def __init__(self, config: dict = None) -> None:
        config = config or {}
        self.signal_file = Path(config.get("signal_file", "data/signals/signal.jsonl"))
        self.ready_file = Path(config.get("signal_ready_file", "data/signals/signal.ready"))
        self._consumed_ids: set[str] = set()

    def _load_signals(self) -> list[dict]:
        """Read new signals from file. Uses .ready flag to avoid partial reads."""
        signals = []
        if not self.ready_file.exists():
            return signals

        if self.signal_file.exists():
            with open(self.signal_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            s = json.loads(line)
                            if s.get("signal_id") not in self._consumed_ids:
                                signals.append(s)
                        except json.JSONDecodeError:
                            continue

        self.ready_file.unlink(missing_ok=True)
        self._consumed_ids.update(s["signal_id"] for s in signals if s.get("signal_id"))
        return signals
