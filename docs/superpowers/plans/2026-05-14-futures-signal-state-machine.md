# Futures Signal State Machine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make SignalGenerator stateful in futures mode so it produces OPEN_LONG/CLOSE_LONG/OPEN_SHORT/CLOSE_SHORT with proper holding periods, while keeping spot mode backward-compatible.

**Architecture:** Add a `mode` parameter and internal position state to SignalGenerator. In futures mode, transitions between FLAT/LONG/SHORT emit the appropriate open/close signals. WalkForwardBacktester reuses one generator instance across all test windows so position state persists.

**Tech Stack:** Python 3.11, pandas, numpy, pytest

---

## File Structure

```
quant/factor_studio/signal/generator.py    — Modify: add mode, exit_threshold, state machine
quant/factor_studio/backtest/walk_forward.py — Modify: reuse generator across windows, pass mode
quant/config/paper_trading.yaml            — Modify: add mode field
quant/tests/test_generator.py              — Modify: add futures mode tests
quant/tests/test_walk_forward.py           — Modify: add cross-window state test
```

---

### Task 1: SignalGenerator futures mode with state machine

**Files:**
- Modify: `quant/factor_studio/signal/generator.py`
- Modify: `quant/tests/test_generator.py`

- [ ] **Step 1: Write failing tests for futures mode**

Add to `quant/tests/test_generator.py`:

```python
import numpy as np
from datetime import datetime, timezone
from contracts import FactorValue, Signal
from factor_studio.signal.generator import SignalGenerator


def _make_fvs(strengths: list[float], factor_name="f_test") -> list[FactorValue]:
    """Helper: create FactorValues that will produce given weighted strengths.

    With a single factor of weight=1.0, the raw factor value equals the final strength.
    """
    base = datetime(2026, 5, 1, tzinfo=timezone.utc)
    from datetime import timedelta
    return [
        FactorValue(
            timestamp=base + timedelta(hours=i),
            symbol="BTC/USDT:USDT",
            factor_name=factor_name,
            value=s,
        )
        for i, s in enumerate(strengths)
    ]


class TestFuturesMode:
    def test_flat_to_long(self):
        """FLAT + strength >= entry_threshold → OPEN_LONG."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([0.3])
        signals = gen.generate(fvs, strategy="test")
        assert len(signals) == 1
        assert signals[0].signal == "OPEN_LONG"
        assert signals[0].position == 1.0
        assert gen.position == "LONG"

    def test_long_stays_long(self):
        """LONG + strength still above exit → no signal."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([0.3, 0.25, 0.15])
        signals = gen.generate(fvs, strategy="test")
        # First bar: OPEN_LONG. Bars 2-3: strength > exit(0.1), stay LONG, no signal.
        assert len(signals) == 1
        assert signals[0].signal == "OPEN_LONG"
        assert gen.position == "LONG"

    def test_long_to_flat(self):
        """LONG + strength < exit_threshold → CLOSE_LONG."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([0.3, 0.05])
        signals = gen.generate(fvs, strategy="test")
        assert len(signals) == 2
        assert signals[0].signal == "OPEN_LONG"
        assert signals[1].signal == "CLOSE_LONG"
        assert signals[1].position == 0.0
        assert gen.position == "FLAT"

    def test_flat_to_short(self):
        """FLAT + strength <= -entry_threshold → OPEN_SHORT."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([-0.3])
        signals = gen.generate(fvs, strategy="test")
        assert len(signals) == 1
        assert signals[0].signal == "OPEN_SHORT"
        assert signals[0].position == 1.0
        assert gen.position == "SHORT"

    def test_short_to_flat(self):
        """SHORT + strength > -exit_threshold → CLOSE_SHORT."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([-0.3, -0.05])
        signals = gen.generate(fvs, strategy="test")
        assert len(signals) == 2
        assert signals[0].signal == "OPEN_SHORT"
        assert signals[1].signal == "CLOSE_SHORT"
        assert signals[1].position == 0.0
        assert gen.position == "FLAT"

    def test_long_to_short_reversal(self):
        """LONG + strength <= -entry → CLOSE_LONG then OPEN_SHORT (same bar)."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([0.3, -0.3])
        signals = gen.generate(fvs, strategy="test")
        assert len(signals) == 3
        assert signals[0].signal == "OPEN_LONG"
        assert signals[1].signal == "CLOSE_LONG"
        assert signals[2].signal == "OPEN_SHORT"
        assert gen.position == "SHORT"

    def test_short_to_long_reversal(self):
        """SHORT + strength >= entry → CLOSE_SHORT then OPEN_LONG (same bar)."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([-0.3, 0.3])
        signals = gen.generate(fvs, strategy="test")
        assert len(signals) == 3
        assert signals[0].signal == "OPEN_SHORT"
        assert signals[1].signal == "CLOSE_SHORT"
        assert signals[2].signal == "OPEN_LONG"
        assert gen.position == "LONG"

    def test_spot_mode_unchanged(self):
        """Spot mode still produces BUY/SELL without state."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="spot",
        )
        fvs = _make_fvs([0.3, 0.4, -0.3])
        signals = gen.generate(fvs, strategy="test")
        assert all(s.signal in ("BUY", "SELL") for s in signals)
        assert len(signals) == 3

    def test_reset_clears_state(self):
        """reset() returns generator to FLAT."""
        gen = SignalGenerator(
            weights={"f_test": 1.0}, min_strength=0.2,
            mode="futures", exit_threshold=0.1,
        )
        fvs = _make_fvs([0.3])
        gen.generate(fvs, strategy="test")
        assert gen.position == "LONG"
        gen.reset()
        assert gen.position == "FLAT"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/test_generator.py::TestFuturesMode -v"`
Expected: FAIL — `SignalGenerator` doesn't accept `mode` or `exit_threshold` params yet.

- [ ] **Step 3: Implement futures mode in SignalGenerator**

Replace `quant/factor_studio/signal/generator.py` with:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/test_generator.py -v"`
Expected: ALL pass (both existing tests and new TestFuturesMode).

- [ ] **Step 5: Commit**

```bash
git add quant/factor_studio/signal/generator.py quant/tests/test_generator.py
git commit -m "feat(signal): futures mode state machine in SignalGenerator"
```

---

### Task 2: WalkForwardBacktester cross-window state persistence

**Files:**
- Modify: `quant/factor_studio/backtest/walk_forward.py`
- Modify: `quant/tests/test_walk_forward.py`

- [ ] **Step 1: Write failing test for cross-window state**

Add to `quant/tests/test_walk_forward.py`:

```python
def test_walk_forward_futures_mode_cross_window_state():
    """In futures mode, position state persists across test windows.

    If window 1 ends in LONG state, window 2 should NOT emit OPEN_LONG again
    unless position was closed first.
    """
    import numpy as np
    import pandas as pd
    from datetime import datetime, timedelta
    from contracts import FactorDefinition

    rng = np.random.default_rng(99)
    n = 700  # train=400 + test=100 + test=100 + buffer
    base = datetime(2026, 4, 1)
    close = 90000 + np.cumsum(rng.standard_normal(n) * 50)

    df = pd.DataFrame({
        "timestamp": [base + timedelta(minutes=15 * i) for i in range(n)],
        "symbol": ["BTC/USDT:USDT"] * n,
        "open": close - 20,
        "high": close + 50,
        "low": close - 50,
        "close": close,
        "volume": rng.integers(100, 500, n).astype(float),
        "funding_rate": np.zeros(n),
        "open_interest": np.ones(n) * 100000,
    })
    from data_hub.features.preprocessing import compute_features
    df = compute_features(df)

    # Use a factor that will produce consistently positive values (momentum in uptrend)
    factors = [FactorDefinition(
        name="f_momentum_20", economic_rationale="test",
        formula="returns_20", params={"window": 20}, category="momentum",
    )]

    from factor_studio.backtest.walk_forward import WalkForwardBacktester
    bt = WalkForwardBacktester(
        train_window=400, test_window=100, step=100,
        min_strength=0.01, strategy="test", timeframe="15m",
        mode="futures",
    )
    signals = bt.run(df, factors)

    # With futures mode, we should NOT see consecutive OPEN_LONG without a CLOSE in between
    open_long_count = sum(1 for s in signals if s.signal == "OPEN_LONG")
    close_long_count = sum(1 for s in signals if s.signal == "CLOSE_LONG")

    # If state persists across windows, open_long_count should be small
    # (not one per bar like in stateless mode)
    # At minimum: opens <= closes + 1 (one might still be open at end)
    assert open_long_count <= close_long_count + 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/test_walk_forward.py::test_walk_forward_futures_mode_cross_window_state -v"`
Expected: FAIL — `WalkForwardBacktester` doesn't accept `mode` parameter yet.

- [ ] **Step 3: Modify WalkForwardBacktester to support mode**

Replace `quant/factor_studio/backtest/walk_forward.py`:

```python
"""factor_studio/backtest/walk_forward.py — no-lookahead walk-forward signal generation.

Algorithm:
  for each test window [t_start, t_end) starting at train_window:
      train_slice = df[t_start - train_window : t_start]
      compute factor values on full history up to t_end (features look backward only)
      compute IC of each factor over train_slice's forward returns
      use those IC values as weights (normalized, sign-preserved)
      run SignalGenerator on factor values for the test window
      collect signals
      advance t_start by step
"""
import numpy as np
import pandas as pd
from contracts import FactorDefinition, FactorValue, Signal
from factor_studio.library.compiler import FactorCompiler
from factor_studio.evaluation.evaluator import FactorEvaluator
from factor_studio.signal.generator import SignalGenerator


class WalkForwardBacktester:
    def __init__(
        self,
        train_window: int,
        test_window: int,
        step: int,
        min_strength: float,
        strategy: str,
        timeframe: str,
        mode: str = "spot",
        exit_threshold: float = 0.1,
    ):
        self.train_window = train_window
        self.test_window = test_window
        self.step = step
        self.min_strength = min_strength
        self.strategy = strategy
        self.timeframe = timeframe
        self.mode = mode
        self.exit_threshold = exit_threshold

    def run(self, df: pd.DataFrame, factors: list[FactorDefinition]) -> list[Signal]:
        compiler = FactorCompiler()
        compiled = {fd.name: compiler.compile(fd) for fd in factors}
        all_values: dict[str, list[FactorValue]] = {name: fn(df) for name, fn in compiled.items()}

        evaluator = FactorEvaluator()
        fwd_returns = df["close"].pct_change().shift(-1).reset_index(drop=True)

        signals: list[Signal] = []
        n = len(df)
        t = self.train_window

        # In futures mode, reuse one generator to preserve position state across windows.
        # In spot mode, create fresh generator per window (stateless, backward-compatible).
        persistent_gen = None
        if self.mode == "futures":
            persistent_gen = SignalGenerator(
                weights={}, min_strength=self.min_strength,
                timeframe=self.timeframe, mode="futures",
                exit_threshold=self.exit_threshold,
            )

        while t + self.test_window <= n:
            train_start = t - self.train_window
            weights: dict[str, float] = {}
            ic_signs: dict[str, float] = {}
            for name, fvs in all_values.items():
                train_fv = fvs[train_start:t]
                train_ret = fwd_returns.iloc[train_start:t].reset_index(drop=True)
                try:
                    ic = evaluator.compute_ic(train_fv, train_ret)
                except ValueError:
                    continue
                if np.isnan(ic):
                    continue
                weights[name] = abs(ic)
                ic_signs[name] = float(np.sign(ic)) if ic != 0 else 1.0

            if weights:
                test_fv: list[FactorValue] = []
                for name, fvs in all_values.items():
                    if name not in weights:
                        continue
                    sign = ic_signs[name]
                    for fv in fvs[t:t + self.test_window]:
                        test_fv.append(FactorValue(
                            timestamp=fv.timestamp,
                            symbol=fv.symbol,
                            factor_name=fv.factor_name,
                            value=fv.value * sign if not np.isnan(fv.value) else float("nan"),
                        ))

                if self.mode == "futures":
                    persistent_gen.weights = weights
                    signals.extend(persistent_gen.generate(test_fv, strategy=self.strategy))
                else:
                    gen = SignalGenerator(
                        weights=weights, min_strength=self.min_strength,
                        timeframe=self.timeframe, mode="spot",
                    )
                    signals.extend(gen.generate(test_fv, strategy=self.strategy))

            t += self.step
        return signals
```

- [ ] **Step 4: Run all walk_forward tests**

Run: `conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/test_walk_forward.py -v"`
Expected: ALL pass (existing tests use default mode="spot", new test uses mode="futures").

- [ ] **Step 5: Commit**

```bash
git add quant/factor_studio/backtest/walk_forward.py quant/tests/test_walk_forward.py
git commit -m "feat(walk-forward): cross-window state persistence in futures mode"
```

---

### Task 3: Config propagation + integration test

**Files:**
- Modify: `quant/config/paper_trading.yaml`
- Modify: `tools/paper_trader.py`
- Modify: `tools/dashboard_backtest.py`

- [ ] **Step 1: Add mode to paper_trading.yaml**

Add `mode: futures` to `quant/config/paper_trading.yaml`:

```yaml
symbol: BTC/USDT:USDT
timeframe: 15m
exchange: binance
data_period: 25d
train_window: 400
test_window: 100
min_strength: 0.2
exit_threshold: 0.1
mode: futures
strategy: pump_coin_factors
tick_interval_seconds: 900
freqtrade_config: quant/trading/config/freqtrade_config_futures.json
signals_dir: user_data/signals
```

- [ ] **Step 2: Pass mode in paper_trader.py generate_signals**

In `tools/paper_trader.py`, modify the `generate_signals` function. Change the WalkForwardBacktester instantiation:

```python
    backtester = WalkForwardBacktester(
        train_window=train_window,
        test_window=test_window,
        step=test_window,
        min_strength=min_strength,
        strategy=strategy,
        timeframe=timeframe,
        mode=cfg.get("mode", "spot"),
        exit_threshold=cfg.get("exit_threshold", 0.1),
    )
```

- [ ] **Step 3: Pass mode in dashboard_backtest.py run_backtest**

In `tools/dashboard_backtest.py`, modify the `run_backtest` function signature to accept `mode`:

```python
def run_backtest(
    df: pd.DataFrame,
    strategy: str,
    symbol: str,
    timeframe: str,
    period: str,
    data_source: str,
    train_window: int = 400,
    test_window: int = 100,
    min_strength: float = 0.2,
    mode: str = "futures",
    exit_threshold: float = 0.1,
) -> dict:
```

And change the WalkForwardBacktester instantiation inside:

```python
    backtester = WalkForwardBacktester(
        train_window=train_window,
        test_window=test_window,
        step=test_window,
        min_strength=min_strength,
        strategy=strategy,
        timeframe=timeframe,
        mode=mode,
        exit_threshold=exit_threshold,
    )
```

- [ ] **Step 4: Run full test suite**

Run: `conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/ -v -m 'not slow'"`
Expected: ALL pass. No regressions.

- [ ] **Step 5: Run paper_trader --once to verify futures signals**

Run: `conda run -n freqtrade python tools/paper_trader.py --once`
Expected: Signals now show OPEN_LONG/CLOSE_LONG/OPEN_SHORT/CLOSE_SHORT instead of BUY/SELL.

- [ ] **Step 6: Commit**

```bash
git add quant/config/paper_trading.yaml tools/paper_trader.py tools/dashboard_backtest.py
git commit -m "feat(signal): propagate futures mode to paper trader and dashboard"
```

---

## Self-Review

**Spec coverage:**
- State machine transitions (6 cases) ✓ — Task 1 tests + implementation
- Spot mode backward compatibility ✓ — Task 1 `test_spot_mode_unchanged`
- Cross-window state persistence ✓ — Task 2
- Signal ordering (CLOSE before OPEN on reversal) ✓ — Task 1 `test_long_to_short_reversal`
- Config propagation ✓ — Task 3
- `reset()` method ✓ — Task 1 `test_reset_clears_state`
- `position` property ✓ — used in all Task 1 tests

**Placeholder scan:** None found.

**Type consistency:**
- `SignalGenerator(weights, min_strength, timeframe, mode, exit_threshold)` — consistent across Task 1 and Task 2
- `WalkForwardBacktester(..., mode, exit_threshold)` — consistent across Task 2 and Task 3
- `gen.position` property — used in tests, defined in implementation
- `gen.reset()` — used in test, defined in implementation
