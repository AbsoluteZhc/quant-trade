"""tests/test_mining.py — unit tests for auto mining engine."""
import numpy as np
import pandas as pd
import pytest


class TestLgbmRanker:
    def _make_df(self, n=500):
        """Synthetic DataFrame with known feature importance."""
        np.random.seed(42)
        df = pd.DataFrame({
            "returns_1": np.random.randn(n) * 0.01,
            "returns_5": np.random.randn(n) * 0.02,
            "returns_20": np.random.randn(n) * 0.05,
            "volatility_20": np.abs(np.random.randn(n)) * 0.01,
            "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
            "funding_rate": np.random.randn(n) * 0.001,
            "open_interest": np.abs(np.random.randn(n)) * 1e6,
            "noise_1": np.random.randn(n),
            "noise_2": np.random.randn(n),
        })
        # Target: strongly correlated with returns_20 and funding_rate
        forward_returns = 0.6 * df["returns_20"] + 0.3 * df["funding_rate"] * 100 + np.random.randn(n) * 0.005
        return df, pd.Series(forward_returns)

    def test_rank_features_returns_sorted_list(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        df, fwd = self._make_df()
        result = rank_features(df, fwd, top_n=5)
        assert isinstance(result, list)
        assert len(result) == 5
        assert all(isinstance(r, tuple) and len(r) == 2 for r in result)
        # Each tuple is (feature_name: str, importance: float)
        assert all(isinstance(r[0], str) for r in result)
        assert all(isinstance(r[1], float) for r in result)

    def test_rank_features_top_features_are_predictive(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        df, fwd = self._make_df(n=2000)
        result = rank_features(df, fwd, top_n=3)
        top_names = [r[0] for r in result]
        # returns_20 and funding_rate should be in top 3
        assert "returns_20" in top_names

    def test_rank_features_importance_descending(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        df, fwd = self._make_df()
        result = rank_features(df, fwd, top_n=9)
        importances = [r[1] for r in result]
        assert importances == sorted(importances, reverse=True)


class TestGplearnMiner:
    def _make_df(self, n=300):
        np.random.seed(42)
        df = pd.DataFrame({
            "returns_5": np.random.randn(n) * 0.02,
            "returns_20": np.random.randn(n) * 0.05,
            "volatility_20": np.abs(np.random.randn(n)) * 0.01,
            "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
            "funding_rate": np.random.randn(n) * 0.001,
        })
        forward_returns = 0.5 * df["returns_20"] + 0.3 * df["volatility_20"] + np.random.randn(n) * 0.01
        return df, pd.Series(forward_returns)

    def test_mine_returns_candidates(self):
        from factor_studio.mining.gplearn_miner import SymbolicMiner, CandidateFactor
        df, fwd = self._make_df()
        miner = SymbolicMiner(generations=5, population_size=100, n_programs=5)
        candidates = miner.mine(df, fwd)
        assert isinstance(candidates, list)
        assert len(candidates) > 0
        assert all(isinstance(c, CandidateFactor) for c in candidates)

    def test_candidate_has_required_fields(self):
        from factor_studio.mining.gplearn_miner import SymbolicMiner
        df, fwd = self._make_df()
        miner = SymbolicMiner(generations=5, population_size=100, n_programs=3)
        candidates = miner.mine(df, fwd)
        c = candidates[0]
        assert hasattr(c, "formula")
        assert hasattr(c, "ic")
        assert hasattr(c, "complexity")
        assert isinstance(c.formula, str)
        assert isinstance(c.ic, float)
        assert isinstance(c.complexity, int)

    def test_formula_translation(self):
        from factor_studio.mining.gplearn_miner import gplearn_to_formula
        # add(X0, X1) with feature_names → (returns_5 + volatility_20)
        result = gplearn_to_formula("add(X0, X1)", ["returns_5", "volatility_20"])
        assert "returns_5" in result
        assert "volatility_20" in result
        assert "+" in result

    def test_formula_translation_nested(self):
        from factor_studio.mining.gplearn_miner import gplearn_to_formula
        result = gplearn_to_formula("mul(sub(X0, X1), X2)", ["a", "b", "c"])
        # Should produce ((a - b) * c)
        assert "a" in result and "b" in result and "c" in result
        assert "-" in result and "*" in result

    def test_formula_translation_div_protected(self):
        from factor_studio.mining.gplearn_miner import gplearn_to_formula
        result = gplearn_to_formula("div(X0, X1)", ["a", "b"])
        assert "1e-10" in result or "0.001" in result
