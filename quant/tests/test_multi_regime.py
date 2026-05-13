"""test_multi_regime.py — IC broken out by market regime."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from contracts import FactorValue
from factor_studio.evaluation.evaluator import FactorEvaluator


def _series(n, rng, corr=0.4):
    x = rng.standard_normal(n)
    r = x * corr + rng.standard_normal(n) * 0.1
    return x, r


def test_multi_regime_ic_produces_three_buckets():
    rng = np.random.default_rng(3)
    n = 600
    x, r = _series(n, rng)
    base = datetime(2026, 1, 1)
    # Bull/bear/ranging proxy: cumulative return over last 30 bars
    prices = pd.Series(100 * np.exp(np.cumsum(r * 0.01)),
                        index=[base + timedelta(hours=i) for i in range(n)])
    fvs = [FactorValue(timestamp=prices.index[i], symbol="BTC/USDT",
                        factor_name="f_test", value=float(x[i])) for i in range(n)]
    evaluator = FactorEvaluator()
    result = evaluator.compute_multi_regime_ic(fvs, pd.Series(r), prices, regime_window=30)
    assert set(result.keys()) == {"bull", "ranging", "bear"}
    assert all("ic" in v and "n" in v for v in result.values())
    assert all(v["n"] > 20 for v in result.values())


def test_multi_regime_ic_rejects_short_window():
    base = datetime(2026, 1, 1)
    prices = pd.Series([100, 101], index=[base, base + timedelta(hours=1)])
    fvs = [FactorValue(timestamp=prices.index[i], symbol="BTC/USDT",
                        factor_name="f_test", value=0.0) for i in range(2)]
    try:
        FactorEvaluator().compute_multi_regime_ic(fvs, pd.Series([0.0, 0.0]), prices, regime_window=30)
    except ValueError as e:
        assert "regime" in str(e).lower() or "window" in str(e).lower()
    else:
        raise AssertionError("expected ValueError")
