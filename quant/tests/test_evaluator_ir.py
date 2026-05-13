"""test_evaluator_ir.py — IR = mean(IC) / stddev(IC) across periods."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from contracts import FactorValue
from factor_studio.evaluation.evaluator import FactorEvaluator


def _period(seed, n=40, corr=0.3):
    base = datetime(2026, 1, 1)
    np.random.seed(seed)
    fv = [FactorValue(timestamp=base + timedelta(hours=i), symbol="BTC/USDT",
                       factor_name="f_test", value=np.random.randn()) for i in range(n)]
    rets = pd.Series([v.value * corr + np.random.randn() * 0.1 for v in fv])
    return fv, rets


def test_compute_ir_across_periods():
    periods = [_period(seed=s) for s in range(10)]
    evaluator = FactorEvaluator()
    ir = evaluator.compute_ir(periods)
    assert ir > 1.0  # stable ~0.3 IC across 10 periods, low vol


def test_ir_requires_min_periods():
    evaluator = FactorEvaluator()
    try:
        evaluator.compute_ir([_period(seed=1)])
    except ValueError as e:
        assert "period" in str(e).lower()
    else:
        raise AssertionError("expected ValueError for single period")


def test_ir_unstable_factor_low():
    # alternating sign → high IC variance → low IR
    periods = []
    for s, c in enumerate([0.4, -0.4, 0.4, -0.4, 0.4, -0.4]):
        periods.append(_period(seed=s, corr=c))
    ir = FactorEvaluator().compute_ir(periods)
    assert abs(ir) < 1.0
