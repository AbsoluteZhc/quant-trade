"""data_hub/pipeline/store.py"""
import os
import glob
import duckdb
import pandas as pd
from dataclasses import asdict
from datetime import datetime
from contracts import OHLCVRow, DerivativesRow


class DuckDBStore:
    """DuckDB + date-partitioned Parquet storage."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self._conn = duckdb.connect()

    def _safe_symbol(self, symbol: str) -> str:
        return symbol.replace("/", "_").replace(":", "_")

    def _parquet_path(self, symbol: str, timeframe: str, date: datetime) -> str:
        sym = self._safe_symbol(symbol)
        dirpath = os.path.join(self.data_dir, sym, timeframe)
        os.makedirs(dirpath, exist_ok=True)
        return os.path.join(dirpath, f"{date.strftime('%Y-%m-%d')}.parquet")

    def write_ohlcv(self, rows: list[OHLCVRow], symbol: str, timeframe: str, date: datetime):
        df = pd.DataFrame([asdict(r) for r in rows])
        if df.empty:
            return
        path = self._parquet_path(symbol, timeframe, date)
        if os.path.exists(path):
            existing = pd.read_parquet(path)
            df = pd.concat([existing, df]).drop_duplicates(subset=["timestamp"], keep="last")
        df.to_parquet(path, index=False)

    def read_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCVRow]:
        sym = self._safe_symbol(symbol)
        pattern = os.path.join(self.data_dir, sym, timeframe, "*.parquet")
        files = glob.glob(pattern)
        if not files:
            return []
        files_sql = ", ".join(f"'{f}'" for f in files)
        query = f"""
            SELECT * FROM read_parquet([{files_sql}])
            WHERE timestamp >= '{start.isoformat()}'
              AND timestamp <= '{end.isoformat()}'
            ORDER BY timestamp
        """
        df = self._conn.execute(query).fetchdf()
        if df.empty:
            return []
        return [OHLCVRow(
            timestamp=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
            symbol=row["symbol"],
            exchange=row["exchange"],
            timeframe=row["timeframe"],
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row["volume"]),
        ) for row in df.to_dict("records")]

    def _parquet_path_derivatives(self, symbol: str, date: datetime) -> str:
        sym = self._safe_symbol(symbol)
        dirpath = os.path.join(self.data_dir, sym, "derivatives")
        os.makedirs(dirpath, exist_ok=True)
        return os.path.join(dirpath, f"{date.strftime('%Y-%m-%d')}.parquet")

    def write_derivatives(self, rows: list[DerivativesRow], symbol: str, date: datetime):
        df = pd.DataFrame([asdict(r) for r in rows])
        if df.empty:
            return
        path = self._parquet_path_derivatives(symbol, date)
        if os.path.exists(path):
            existing = pd.read_parquet(path)
            df = pd.concat([existing, df]).drop_duplicates(subset=["timestamp"], keep="last")
        df = df.sort_values("timestamp")
        df.to_parquet(path, index=False)

    def read_derivatives(self, symbol: str, start: datetime, end: datetime) -> list[DerivativesRow]:
        sym = self._safe_symbol(symbol)
        pattern = os.path.join(self.data_dir, sym, "derivatives", "*.parquet")
        files = glob.glob(pattern)
        if not files:
            return []
        files_sql = ", ".join(f"'{f}'" for f in files)
        query = f"""
            SELECT * FROM read_parquet([{files_sql}])
            WHERE timestamp >= '{start.isoformat()}'
              AND timestamp <= '{end.isoformat()}'
            ORDER BY timestamp
        """
        df = self._conn.execute(query).fetchdf()
        if df.empty:
            return []
        return [DerivativesRow(
            timestamp=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
            symbol=row["symbol"],
            exchange=row["exchange"],
            funding_rate=float(row["funding_rate"]),
            open_interest=float(row["open_interest"]),
        ) for row in df.to_dict("records")]

    def close(self):
        self._conn.close()
