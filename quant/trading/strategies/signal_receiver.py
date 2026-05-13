"""trading/strategies/signal_receiver.py — freqtrade IStrategy driven by JSONL signal bus.

Signal routing:
  Spot:    BUY → enter_long | SELL/CLOSE → exit_long
  Futures: OPEN_LONG → enter_long | CLOSE_LONG/CLOSE → exit_long
           OPEN_SHORT → enter_short | CLOSE_SHORT → exit_short
  BUY/SELL are spot aliases and work in both modes for backward compatibility.
"""
from pathlib import Path
import json
from typing import Dict

import pandas as pd
from pandas import DataFrame

try:
    from freqtrade.strategy import IStrategy  # type: ignore
except ImportError:
    class IStrategy:  # pragma: no cover — test-only stub
        pass


class SignalReceiver(IStrategy):
    """Execution shell. All logic lives upstream; this only reads JSONL signals."""

    timeframe = "15m"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True
    stoploss = -0.10
    trailing_stop = True
    trailing_stop_positive = 0.02
    trailing_stop_positive_offset = 0.04

    startup_candle_count: int = 0
    minimal_roi = {"0": 100}  # disabled — we use explicit exits

    signal_file = Path("user_data/signals/signal.jsonl")
    ready_file = Path("user_data/signals/signal.ready")

    def __init__(self, config: dict | None = None) -> None:
        if config is not None and hasattr(super(), "__init__"):
            try:
                super().__init__(config)
            except TypeError:
                pass
        self._signals_by_ts: Dict[str, list[dict]] = {}
        self._loaded = False

    def _load_all_signals(self) -> None:
        if self._loaded or not self.signal_file.exists():
            return
        with open(self.signal_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                s = json.loads(line)
                key = s["timestamp"]
                self._signals_by_ts.setdefault(key, []).append(s)
        self._loaded = True

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        self._load_all_signals()
        dataframe["enter_signal"] = 0
        dataframe["exit_signal"] = 0
        dataframe["enter_short_signal"] = 0
        dataframe["exit_short_signal"] = 0
        sym = metadata["pair"]
        for i, ts in enumerate(dataframe["date"]):
            key = pd.Timestamp(ts).tz_convert("UTC").isoformat() if pd.Timestamp(ts).tz is not None \
                else pd.Timestamp(ts).tz_localize("UTC").isoformat()
            for sig in self._signals_by_ts.get(key, []):
                if sig["symbol"] != sym:
                    continue
                action = sig["signal"]
                if action in ("BUY", "OPEN_LONG"):
                    dataframe.at[i, "enter_signal"] = 1
                elif action in ("SELL", "CLOSE_LONG", "CLOSE"):
                    dataframe.at[i, "exit_signal"] = 1
                elif action == "OPEN_SHORT":
                    dataframe.at[i, "enter_short_signal"] = 1
                elif action == "CLOSE_SHORT":
                    dataframe.at[i, "exit_short_signal"] = 1
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe["enter_signal"] == 1, "enter_long"] = 1
        dataframe.loc[dataframe["enter_short_signal"] == 1, "enter_short"] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe["exit_signal"] == 1, "exit_long"] = 1
        dataframe.loc[dataframe["exit_short_signal"] == 1, "exit_short"] = 1
        return dataframe
