"""test_compiler.py — factor formula string → callable that produces FactorValue rows."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from contracts import FactorDefinition, FactorValue
from factor_studio.library.compiler import FactorCompiler


def _frame(n=50):
    idx = [datetime(2026, 5, 12) + timedelta(hours=i) for i in range(n)]
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "timestamp": idx,
        "symbol": ["BTC/USDT"] * n,
        "open": 100 + np.cumsum(rng.standard_normal(n)) - 0.5,
        "high": 100 + np.cumsum(rng.standard_normal(n)) + 1,
        "low": 100 + np.cumsum(rng.standard_normal(n)) - 1,
        "close": 100 + np.cumsum(rng.standard_normal(n)),
        "volume": rng.integers(100, 500, n).astype(float),
        "funding_rate": rng.standard_normal(n) * 0.001,
        "open_interest": rng.integers(1_000_000, 2_000_000, n).astype(float),
    })
    from data_hub.features.preprocessing import compute_features
    return compute_features(df)


def test_zscore_formula_compiles():
    fd = FactorDefinition(
        name="f_funding_pressure",
        economic_rationale="…",
        formula="zscore(funding_rate, window=720) * -1",
        params={"window": 20},  # override the 720 for test (params take precedence)
        category="derivatives",
    )
    compiler = FactorCompiler()
    fn = compiler.compile(fd)
    df = _frame()
    values = fn(df)
    assert isinstance(values, list)
    assert all(isinstance(v, FactorValue) for v in values)
    assert len(values) == len(df)
    assert values[0].factor_name == "f_funding_pressure"


def test_pass_through_column_formula():
    fd = FactorDefinition(
        name="f_momentum_20", economic_rationale="…",
        formula="returns_20", params={"window": 20}, category="momentum",
    )
    fn = FactorCompiler().compile(fd)
    out = fn(_frame())
    assert len(out) == 50
    assert out[10].value == _frame()["returns_20"].iloc[10] or pd.isna(out[10].value)


def test_ratio_formula():
    fd = FactorDefinition(
        name="f_volatility_regime", economic_rationale="…",
        formula="volatility_20 / volatility_50 - 1",
        params={}, category="volatility",
    )
    fn = FactorCompiler().compile(fd)
    out = fn(_frame())
    assert len(out) == 50


def test_unsafe_formula_rejected():
    fd = FactorDefinition(
        name="f_bad", economic_rationale="…",
        formula="__import__('os').system('rm -rf /')",
        params={}, category="momentum",
    )
    compiler = FactorCompiler()
    try:
        compiler.compile(fd)
    except ValueError as e:
        assert "unsafe" in str(e).lower() or "disallowed" in str(e).lower()
    else:
        raise AssertionError("expected compiler to reject unsafe formula")


def test_unknown_function_rejected_by_ast_walk():
    """Formula with no dunders bypasses the string check → AST walk must catch it."""
    fd = FactorDefinition(
        name="f_bad_call", economic_rationale="…",
        formula="bogus_fn(close)",
        params={}, category="momentum",
    )
    try:
        FactorCompiler().compile(fd)
    except ValueError as e:
        msg = str(e).lower()
        assert "unknown function" in msg and "bogus_fn" in msg
    else:
        raise AssertionError("expected ValueError for non-whitelisted function")


def test_attribute_access_rejected_by_ast_walk():
    """`close.values` has no dunder but must be rejected via ast.Attribute."""
    fd = FactorDefinition(
        name="f_bad_attr", economic_rationale="…",
        formula="close.values",
        params={}, category="momentum",
    )
    try:
        FactorCompiler().compile(fd)
    except ValueError as e:
        assert "disallowed" in str(e).lower() and "attribute" in str(e).lower()
    else:
        raise AssertionError("expected ValueError for attribute access")


def test_compile_library_runs_all_pump_coin_factors():
    from factor_studio.library.loader import FactorLoader
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")
    compiler = FactorCompiler()
    df = _frame(n=100)
    results: dict[str, list[FactorValue]] = {}
    for fd in factors:
        fn = compiler.compile(fd)
        results[fd.name] = fn(df)
    expected_factors = {
        "f_funding_pressure", "f_oi_surge", "f_oi_direction", "f_funding_momentum",
        "f_momentum_20", "f_trend_strength", "f_multi_momentum", "f_breakout", "f_ma_cross",
        "f_rsi_reversal", "f_price_position_reversal",
        "f_volume_climax", "f_volume_price_divergence", "f_obv_trend",
        "f_volatility_regime", "f_volatility_squeeze",
        "f_vol_corr_divergence", "f_momentum_vol_scaled", "f_vol_momentum_interaction",
        "f_reversal_strength", "f_atr_bb_corr",
    }
    assert set(results.keys()) == expected_factors
    for name, vs in results.items():
        assert len(vs) == 100, f"{name} produced {len(vs)} rows"
