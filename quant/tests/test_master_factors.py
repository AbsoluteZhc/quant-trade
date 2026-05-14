"""tests/test_master_factors.py — validate master factor warehouse"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler


@pytest.fixture(scope="module")
def master_factors():
    loader = FactorLoader()
    return loader.load("master_factors")


class TestMasterFactorWarehouse:

    def test_at_least_70_factors(self, master_factors):
        """Master warehouse should have 70+ expanded factors."""
        assert len(master_factors) >= 70, f"Expected >=70, got {len(master_factors)}"

    def test_no_duplicate_names(self, master_factors):
        """Factor names must be unique after param_grid expansion."""
        names = [f.name for f in master_factors]
        duplicates = set(n for n in names if names.count(n) > 1)
        assert len(duplicates) == 0, f"Duplicate names: {duplicates}"

    def test_all_have_economic_rationale(self, master_factors):
        """Every factor must document its economic logic."""
        for f in master_factors:
            assert f.economic_rationale.strip(), \
                f"{f.name} has empty economic_rationale"
            assert len(f.economic_rationale.strip()) > 20, \
                f"{f.name} rationale too short ({len(f.economic_rationale.strip())} chars)"

    def test_all_have_valid_formula(self, master_factors):
        """Every factor must have a non-empty formula string."""
        for f in master_factors:
            assert f.formula, f"{f.name} has empty formula"
            assert isinstance(f.formula, str), \
                f"{f.name} formula is {type(f.formula).__name__}, not str"

    def test_all_categories_valid(self, master_factors):
        """Every factor must use a recognized category."""
        loader = FactorLoader()
        errors = loader.validate(master_factors)
        cat_errors = [e for e in errors if "category" in e.lower()]
        assert len(cat_errors) == 0, f"Category errors: {cat_errors}"

    def test_all_formulas_compile(self, master_factors):
        """Every factor formula must compile without error."""
        compiler = FactorCompiler()
        failures = []
        for f in master_factors:
            try:
                compiler.compile(f)
            except Exception as e:
                failures.append((f.name, str(e)))
        assert len(failures) == 0, \
            f"{len(failures)}/{len(master_factors)} factors failed to compile:\n" + \
            "\n".join(f"  {n}: {e}" for n, e in failures[:10])

    def test_category_coverage(self, master_factors):
        """Must cover all key factor categories from Alpha158."""
        cats = set(f.category for f in master_factors)
        required = {"momentum", "volatility", "volume", "oscillator",
                    "kbar_pattern", "correlation", "derivatives"}
        missing = required - cats
        assert len(missing) == 0, f"Missing categories: {missing}"

    def test_no_unexpanded_placeholders(self, master_factors):
        """After param_grid expansion, no {placeholder} should remain."""
        for f in master_factors:
            assert "{" not in f.name, \
                f"{f.name} has unexpanded placeholder in name"
            assert "{" not in f.formula, \
                f"{f.name} has unexpanded placeholder in formula: {f.formula!r}"
