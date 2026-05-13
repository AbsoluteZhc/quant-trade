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
    ):
        self.train_window = train_window
        self.test_window = test_window
        self.step = step
        self.min_strength = min_strength
        self.strategy = strategy
        self.timeframe = timeframe

    def run(self, df: pd.DataFrame, factors: list[FactorDefinition]) -> list[Signal]:
        compiler = FactorCompiler()
        compiled = {fd.name: compiler.compile(fd) for fd in factors}
        all_values: dict[str, list[FactorValue]] = {name: fn(df) for name, fn in compiled.items()}

        evaluator = FactorEvaluator()
        fwd_returns = df["close"].pct_change().shift(-1).reset_index(drop=True)

        signals: list[Signal] = []
        n = len(df)
        t = self.train_window
        while t + self.test_window <= n:
            train_start = t - self.train_window
            # weights: abs(IC) — size only. ic_signs: flip factor direction if IC < 0.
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
                # Flip factor values whose IC is negative so generator always sees
                # positively-oriented factors. weight_sum is always positive.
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
                gen = SignalGenerator(weights=weights, min_strength=self.min_strength,
                                       timeframe=self.timeframe)
                signals.extend(gen.generate(test_fv, strategy=self.strategy))
            t += self.step
        return signals
