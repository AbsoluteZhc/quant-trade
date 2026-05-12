"""data_hub/pipeline/validator.py"""
from contracts import OHLCVRow


class Validator:
    def __init__(self, config: dict):
        self.price_positive = config.get("price_positive", True)
        self.volume_non_negative = config.get("volume_non_negative", True)
        self.timestamp_monotonic = config.get("timestamp_monotonic", True)
        self.ohlc_consistent = config.get("ohlc_consistent", True)

    def validate(self, rows: list[OHLCVRow]) -> dict:
        """Returns {status: 'pass'|'warn'|'fail', errors: [...], warnings: [...]}"""
        result = {"status": "pass", "errors": [], "warnings": []}

        for i, row in enumerate(rows):
            row_errs = row.validate()
            for e in row_errs:
                result["warnings"].append(f"Row {i}: {e}")

        if self.timestamp_monotonic:
            for i in range(1, len(rows)):
                if rows[i].timestamp < rows[i-1].timestamp:
                    result["errors"].append(f"Non-monotonic timestamp at row {i}")

        if result["errors"]:
            result["status"] = "fail"
        elif result["warnings"]:
            result["status"] = "warn"

        return result
