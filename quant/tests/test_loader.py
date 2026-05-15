"""tests/test_loader.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from factor_studio.library.loader import FactorLoader
from contracts import FactorDefinition


def test_load_factors():
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")
    assert len(factors) == 21
    assert all(isinstance(f, FactorDefinition) for f in factors)
    assert factors[0].name == "f_funding_pressure"
    assert factors[0].category == "derivatives"
    assert "window" in factors[0].params


def test_validate_missing_category():
    loader = FactorLoader()
    bad = FactorDefinition(
        name="test", economic_rationale="...", formula="x",
        params={}, category=""
    )
    errors = loader.validate([bad])
    assert len(errors) > 0


def test_validate_empty_rationale():
    loader = FactorLoader()
    bad = FactorDefinition(
        name="test", economic_rationale="", formula="x",
        params={}, category="momentum"
    )
    errors = loader.validate([bad])
    assert len(errors) > 0
