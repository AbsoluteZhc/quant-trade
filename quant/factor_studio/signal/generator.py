"""factor_studio/signal/generator.py"""
import pandas as pd
from contracts import Signal, FactorValue


class SignalGenerator:
    def __init__(
        self,
        weights: dict[str, float],
        min_strength: float = 0.5,
        timeframe: str = "15m",
        mode: str = "spot",
        exit_threshold: float = 0.1,
    ):
        self.weights = weights
        self.min_strength = min_strength
        self.timeframe = timeframe
        self.mode = mode
        self.exit_threshold = exit_threshold
        self._position = "FLAT"

    @property
    def position(self) -> str:
        return self._position

    def reset(self) -> None:
        self._position = "FLAT"

    def generate(self, factor_values: list[FactorValue], strategy: str) -> list[Signal]:
        """IC-weighted linear combination -> trading signals."""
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
                continue
            if weight_sum > 0:
                strength = strength / weight_sum

            ts = row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"]
            symbol = row["symbol"]

            if self.mode == "futures":
                new_signals = self._futures_transition(strength, ts, symbol, factors_used, strategy)
                signals.extend(new_signals)
            else:
                sig = self._spot_signal(strength, ts, symbol, factors_used, strategy)
                if sig:
                    signals.append(sig)

        return signals

    def _spot_signal(self, strength, ts, symbol, factors_used, strategy) -> Signal | None:
        if strength >= self.min_strength:
            direction = "BUY"
        elif strength <= -self.min_strength:
            direction = "SELL"
            strength = abs(strength)
        else:
            return None

        strength = min(strength, 1.0)
        return Signal(
            timestamp=ts, symbol=symbol, signal=direction,
            strength=round(strength, 4),
            position=1.0 if direction == "BUY" else 0.0,
            strategy=strategy, factors=factors_used,
            metadata={"timeframe": self.timeframe, "expires_at": ""},
        )

    def _futures_transition(self, strength, ts, symbol, factors_used, strategy) -> list[Signal]:
        result = []
        entry = self.min_strength
        exit_t = self.exit_threshold

        def _make_signal(direction: str, pos: float) -> Signal:
            return Signal(
                timestamp=ts, symbol=symbol, signal=direction,
                strength=round(min(abs(strength), 1.0), 4),
                position=pos, strategy=strategy, factors=factors_used,
                metadata={"timeframe": self.timeframe, "expires_at": ""},
            )

        if self._position == "FLAT":
            if strength >= entry:
                result.append(_make_signal("OPEN_LONG", 1.0))
                self._position = "LONG"
            elif strength <= -entry:
                result.append(_make_signal("OPEN_SHORT", 1.0))
                self._position = "SHORT"

        elif self._position == "LONG":
            if strength <= -entry:
                result.append(_make_signal("CLOSE_LONG", 0.0))
                result.append(_make_signal("OPEN_SHORT", 1.0))
                self._position = "SHORT"
            elif strength < exit_t:
                result.append(_make_signal("CLOSE_LONG", 0.0))
                self._position = "FLAT"

        elif self._position == "SHORT":
            if strength >= entry:
                result.append(_make_signal("CLOSE_SHORT", 0.0))
                result.append(_make_signal("OPEN_LONG", 1.0))
                self._position = "LONG"
            elif strength > -exit_t:
                result.append(_make_signal("CLOSE_SHORT", 0.0))
                self._position = "FLAT"

        return result
