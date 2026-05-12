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
            return [type(rows[0])(**row) for _, row in df.iterrows()]
        return rows

    def _fill_gaps(self, rows):
        if not rows:
            return rows
        cls = type(rows[0])
        rows.sort(key=lambda r: r.timestamp)
        expected_tf = pd.Timedelta(rows[-1].timeframe.replace("m", "min").replace("h", "hour").replace("d", "day"))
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
