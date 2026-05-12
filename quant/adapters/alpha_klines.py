"""adapters/alpha_klines.py — Thin adapter for Binance Alpha klines → unified OHLCV schema"""
import pandas as pd
from datetime import datetime
from contracts import OHLCVRow


class AlphaKlinesAdapter:
    """Wraps your existing BN Alpha klines script.

    Your script produces raw data (list of dicts or file).
    This adapter translates to the unified OHLCVRow schema.
    """

    STANDARD_COLUMN_MAP = {
        "open_time": "timestamp",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
    }

    def adapt(self, raw_data: list[dict], symbol: str, timeframe: str = "1m") -> list[OHLCVRow]:
        """Convert raw Alpha klines to standardized OHLCV rows.

        Args:
            raw_data: Output of your existing Alpha klines script.
                      Expected format: list of dicts with open_time, open, high, low, close, volume.
            symbol: e.g. "TOKEN/USDT"
            timeframe: e.g. "1m", "5m"
        """
        df = pd.DataFrame(raw_data)
        df = df.rename(columns=self.STANDARD_COLUMN_MAP)

        required = {"timestamp", "open", "high", "low", "close", "volume"}
        rows = []
        for _, row in df.iterrows():
            try:
                # Reject rows where any required field is missing (NaN after rename)
                if not required.issubset(row.index) or row[list(required)].isna().any():
                    continue
                rows.append(OHLCVRow(
                    timestamp=pd.Timestamp(row["timestamp"], unit="ms").to_pydatetime(),
                    symbol=symbol.upper(),
                    exchange="binance_alpha",
                    timeframe=timeframe,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                ))
            except (KeyError, ValueError):
                continue
        return rows
