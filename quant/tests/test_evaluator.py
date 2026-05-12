"""tests/test_evaluator.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from factor_studio.evaluation.evaluator import FactorEvaluator
from contracts import FactorValue


def test_compute_ic():
    """IC = correlation between factor values and forward returns."""
    base = datetime(2026, 5, 12)
    n = 200
    np.random.seed(42)
    factor_vals = [
        FactorValue(timestamp=base + timedelta(hours=i), symbol="BTC/USDT",
                    factor_name="f_test", value=np.random.randn())
        for i in range(n)
    ]
    forward_returns = pd.Series([fv.value * 0.3 + np.random.randn() * 0.1 for fv in factor_vals])
    evaluator = FactorEvaluator()
    ic = evaluator.compute_ic(factor_vals, forward_returns)
    assert 0.2 < abs(ic) < 0.99


def test_ic_sample_size_warning():
    evaluator = FactorEvaluator()
    msg = evaluator._sample_size_note(n=12)
    assert "caution" in msg.lower() or "small" in msg.lower()
