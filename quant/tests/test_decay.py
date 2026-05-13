"""test_decay.py — IC by forward horizon."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from contracts import FactorValue
from factor_studio.evaluation.decay import compute_ic_decay


def test_ic_decay_declining_horizons():
    """Factor at bar i predicts return from bar i to i+1 well, but not i to i+24."""
    base = datetime(2026, 1, 1)
    n = 500
    rng = np.random.default_rng(11)
    signal = rng.standard_normal(n)
    noise = rng.standard_normal(n) * 0.1
    # r1[i+1] driven by signal[i]: factor at i predicts next-bar return
    r1 = np.zeros(n)
    r1[1:] = signal[:-1] * 0.4 + noise[:-1]
    close = 100 * np.exp(np.cumsum(r1 * 0.01))
    prices = pd.Series(close, index=[base + timedelta(hours=i) for i in range(n)])
    fvs = [FactorValue(timestamp=prices.index[i], symbol="BTC/USDT",
                        factor_name="f_test", value=float(signal[i])) for i in range(n)]

    result = compute_ic_decay(fvs, prices, horizons=[1, 4, 12, 24])
    assert set(result.keys()) == {1, 4, 12, 24}
    assert abs(result[1]) > abs(result[24])  # decay


def test_ic_decay_rejects_horizon_bigger_than_data():
    base = datetime(2026, 1, 1)
    prices = pd.Series([100, 101, 102], index=[base + timedelta(hours=i) for i in range(3)])
    fvs = [FactorValue(timestamp=prices.index[i], symbol="BTC/USDT",
                        factor_name="f_test", value=0.1) for i in range(3)]
    try:
        compute_ic_decay(fvs, prices, horizons=[1, 50])
    except ValueError as e:
        assert "horizon" in str(e).lower()
    else:
        raise AssertionError("expected ValueError")
