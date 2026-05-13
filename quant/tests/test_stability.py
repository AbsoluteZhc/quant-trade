"""test_stability.py — rolling window IC stability metrics."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from contracts import FactorValue
from factor_studio.evaluation.stability import rolling_ic_stability


def test_stable_factor_high_sign_consistency():
    base = datetime(2026, 1, 1)
    rng = np.random.default_rng(0)
    n = 400
    x = rng.standard_normal(n)
    r = x * 0.4 + rng.standard_normal(n) * 0.3
    fvs = [FactorValue(timestamp=base + timedelta(hours=i), symbol="BTC/USDT",
                        factor_name="f_test", value=float(x[i])) for i in range(n)]
    rets = pd.Series(r)
    stats = rolling_ic_stability(fvs, rets, window=50, step=20)
    assert stats["n_windows"] > 10
    assert stats["same_sign_fraction"] > 0.8
    assert stats["ic_std"] < 0.3


def test_unstable_factor_low_sign_consistency():
    base = datetime(2026, 1, 1)
    rng = np.random.default_rng(7)
    n = 400
    x = rng.standard_normal(n)
    # half the sample has positive IC, half negative → unstable
    flip = np.concatenate([np.ones(200), -np.ones(200)])
    r = x * 0.4 * flip + rng.standard_normal(n) * 0.3
    fvs = [FactorValue(timestamp=base + timedelta(hours=i), symbol="BTC/USDT",
                        factor_name="f_test", value=float(x[i])) for i in range(n)]
    rets = pd.Series(r)
    stats = rolling_ic_stability(fvs, rets, window=50, step=20)
    assert stats["same_sign_fraction"] < 0.75
