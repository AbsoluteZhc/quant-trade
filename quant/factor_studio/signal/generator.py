"""factor_studio/signal/generator.py"""
import pandas as pd
from contracts import Signal, FactorValue


class SignalGenerator:
    def __init__(self, weights: dict[str, float], min_strength: float = 0.5, timeframe: str = "15m"):
        self.weights = weights
        self.min_strength = min_strength
        self.timeframe = timeframe

    def generate(self, factor_values: list[FactorValue], strategy: str) -> list[Signal]:
        """IC-weighted linear combination → trading signals."""
        df = pd.DataFrame([fv.__dict__ for fv in factor_values])
        if df.empty:
            return []

        pivot = df.pivot_table(
            index=["timestamp", "symbol"], columns="factor_name", values="value", aggfunc="last"
        ).reset_index()

        signals = []
        for _, row in pivot.iterrows():
            strength = 0.0
            weight_sum = 0.0
            factors_used = {}
            for fname, weight in self.weights.items():
                if fname in row.index and not pd.isna(row[fname]):
                    strength += weight * float(row[fname])
                    weight_sum += weight
                    factors_used[fname] = float(row[fname])
            if not factors_used:
                import warnings
                warnings.warn(f"No matching factors found for {row['symbol']} at {row['timestamp']}. Check weights keys.")
                continue
            if weight_sum > 0:
                strength = strength / weight_sum

            if strength >= self.min_strength:
                signal_direction = "BUY"
            elif strength <= -self.min_strength:
                signal_direction = "SELL"
                strength = abs(strength)
            else:
                continue

            strength = min(strength, 1.0)
            signals.append(Signal(
                timestamp=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
                symbol=row["symbol"],
                signal=signal_direction,
                strength=round(strength, 4),
                position=1.0 if signal_direction == "BUY" else 0.0,
                strategy=strategy,
                factors=factors_used,
                metadata={"timeframe": self.timeframe, "expires_at": ""}
            ))
        return signals
