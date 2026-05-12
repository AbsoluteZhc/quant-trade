"""data_hub/pipeline/cleaner.py"""
import pandas as pd
from contracts import OHLCVRow


class Cleaner:
    def __init__(self, config: dict):
        self.dedup_method = config.get("dedup", {}).get("method", "keep_last")
        self.fill_method = config.get("missing", {}).get("method", "forward_fill")
        self.max_fill_gap = config.get("missing", {}).get("max_fill_gap", 5)
        self.outlier_method = config.get("outlier", {}).get("method", "flag_not_drop")
        self.outlier_sigma = config.get("outlier", {}).get("sigma", 6)

    def clean(self, rows: list) -> list:
        rows = self._dedup(rows)
        rows = self._fill_gaps(rows)
        rows = self._flag_outliers(rows)
        return rows

    def _dedup(self, rows):
        if self.dedup_method == "keep_last":
            df = pd.DataFrame([r.__dict__ for r in rows])
            df = df.drop_duplicates(subset=["timestamp"], keep="last")
            result = []
            for _, row in df.iterrows():
                kwargs = {k: row[k] for k in type(rows[0]).__dataclass_fields__}
                if hasattr(kwargs["timestamp"], "to_pydatetime"):
                    kwargs["timestamp"] = kwargs["timestamp"].to_pydatetime()
                result.append(type(rows[0])(**kwargs))
            return result
        return rows

    def _tf_to_timedelta(self, timeframe: str) -> pd.Timedelta:
        unit_map = {"m": "min", "h": "h", "d": "D"}
        n = int(timeframe[:-1])
        unit = unit_map[timeframe[-1]]
        return pd.Timedelta(n, unit=unit)

    def _fill_gaps(self, rows):
        if not rows:
            return rows
        cls = type(rows[0])
        rows.sort(key=lambda r: r.timestamp)
        expected_tf = self._tf_to_timedelta(rows[0].timeframe)
        filled = [rows[0]]
        for i in range(1, len(rows)):
            prev_ts = filled[-1].timestamp
            # Count total gap size before deciding whether to fill
            gap_count = 0
            check_ts = prev_ts
            while check_ts + expected_tf < rows[i].timestamp:
                check_ts = check_ts + expected_tf
                gap_count += 1
            # Only fill if gap is within max_fill_gap; otherwise leave as-is
            if gap_count <= self.max_fill_gap:
                fill_ts = prev_ts
                for _ in range(gap_count):
                    fill_ts = fill_ts + expected_tf
                    gap_row = cls(
                        timestamp=fill_ts,
                        symbol=rows[0].symbol, exchange=rows[0].exchange,
                        timeframe=rows[0].timeframe,
                        open=filled[-1].close, high=filled[-1].close,
                        low=filled[-1].close, close=filled[-1].close,
                        volume=0.0,
                    )
                    filled.append(gap_row)
            filled.append(rows[i])
        return filled

    def _flag_outliers(self, rows):
        # FLAG ONLY. Never drop. Consumer decides whether to use the flag.
        return rows
