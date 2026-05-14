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


class TestCandidateFilter:
    def _make_candidates(self):
        from factor_studio.mining.gplearn_miner import CandidateFactor
        return [
            CandidateFactor(formula="(returns_20 + volatility_20)", formula_gplearn="add(X0, X1)", ic=0.08, complexity=3),
            CandidateFactor(formula="(returns_5 * volume_ratio)", formula_gplearn="mul(X0, X1)", ic=0.04, complexity=3),
            CandidateFactor(formula="(returns_20 - returns_5)", formula_gplearn="sub(X0, X1)", ic=0.01, complexity=3),  # below threshold
            CandidateFactor(formula="a_very_complex_formula", formula_gplearn="complex", ic=0.06, complexity=25),  # too complex
        ]

    def _make_symbol_dfs(self, n=200):
        np.random.seed(42)
        dfs = {}
        for sym in ["BTC/USDT", "ETH/USDT", "SOL/USDT"]:
            dfs[sym] = pd.DataFrame({
                "returns_5": np.random.randn(n) * 0.02,
                "returns_20": np.random.randn(n) * 0.05,
                "volatility_20": np.abs(np.random.randn(n)) * 0.01,
                "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
                "funding_rate": np.random.randn(n) * 0.001,
                "close": 100 + np.cumsum(np.random.randn(n) * 0.5),
            })
        return dfs

    def test_filter_removes_low_ic(self):
        from factor_studio.mining.candidate_filter import CandidateFilter
        candidates = self._make_candidates()
        filt = CandidateFilter(ic_threshold=0.03, max_complexity=20, min_symbols_stable=1)
        result = filt.filter(candidates, symbol_dfs=None, existing_factors=None)
        formulas = [c.formula for c in result]
        # ic=0.01 candidate should be removed
        assert "(returns_20 - returns_5)" not in formulas

    def test_filter_removes_too_complex(self):
        from factor_studio.mining.candidate_filter import CandidateFilter
        candidates = self._make_candidates()
        filt = CandidateFilter(ic_threshold=0.02, max_complexity=20, min_symbols_stable=1)
        result = filt.filter(candidates, symbol_dfs=None, existing_factors=None)
        complexities = [c.complexity for c in result]
        assert all(c <= 20 for c in complexities)

    def test_filter_cross_symbol_stability(self):
        from factor_studio.mining.candidate_filter import CandidateFilter, compute_formula_ic
        from factor_studio.mining.gplearn_miner import CandidateFactor
        symbol_dfs = self._make_symbol_dfs()
        candidate = CandidateFactor(
            formula="(returns_20 + volatility_20)",
            formula_gplearn="add(X0, X1)",
            ic=0.05,
            complexity=3,
        )
        # compute_formula_ic should return a dict of {symbol: ic}
        ics = compute_formula_ic(candidate.formula, symbol_dfs)
        assert isinstance(ics, dict)
        assert len(ics) == 3

    def test_filter_correlation_with_existing(self):
        from factor_studio.mining.candidate_filter import CandidateFilter
        from factor_studio.mining.gplearn_miner import CandidateFactor
        # Two candidates with identical formula → one should be filtered
        candidates = [
            CandidateFactor(formula="(returns_20 + volatility_20)", formula_gplearn="add(X0, X1)", ic=0.08, complexity=3),
            CandidateFactor(formula="(returns_20 + volatility_20)", formula_gplearn="add(X0, X1)", ic=0.07, complexity=3),
        ]
        filt = CandidateFilter(ic_threshold=0.02, max_complexity=20, min_symbols_stable=1, max_correlation=0.7)
        # Without symbol_dfs, skip stability check
        result = filt.filter(candidates, symbol_dfs=None, existing_factors=None)
        # Dedup by formula should keep only one
        assert len(result) <= 1 or result[0].formula != result[1].formula


class TestMiningIntegration:
    """End-to-end: LightGBM → gplearn → filter pipeline on synthetic data."""

    def _make_multi_symbol_data(self, n=500):
        np.random.seed(42)
        dfs = {}
        for sym in ["BTC/USDT", "ETH/USDT", "SOL/USDT"]:
            df = pd.DataFrame({
                "close": 100 + np.cumsum(np.random.randn(n) * 0.5),
                "returns_5": np.random.randn(n) * 0.02,
                "returns_20": np.random.randn(n) * 0.05,
                "volatility_20": np.abs(np.random.randn(n)) * 0.01,
                "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
                "funding_rate": np.random.randn(n) * 0.001,
            })
            dfs[sym] = df
        return dfs

    def test_full_pipeline(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        from factor_studio.mining.gplearn_miner import SymbolicMiner
        from factor_studio.mining.candidate_filter import CandidateFilter

        dfs = self._make_multi_symbol_data()
        primary = dfs["BTC/USDT"]

        feature_cols = ["returns_5", "returns_20", "volatility_20", "volume_ratio", "funding_rate"]
        X = primary[feature_cols]
        fwd = primary["close"].pct_change(4).shift(-4)

        # LightGBM
        ranked = rank_features(X, fwd, top_n=5)
        assert len(ranked) == 5
        top_names = [r[0] for r in ranked]

        # gplearn (small for speed)
        miner = SymbolicMiner(generations=3, population_size=50, n_programs=5)
        candidates = miner.mine(X[top_names], fwd)
        assert len(candidates) > 0

        # Filter (relaxed thresholds for synthetic data)
        filt = CandidateFilter(ic_threshold=0.01, max_complexity=20, min_symbols_stable=1)
        stability_dfs = {sym: df[top_names + ["close"]] for sym, df in dfs.items()
                         if all(c in df.columns for c in top_names)}
        filtered = filt.filter(candidates, symbol_dfs=stability_dfs, existing_factors=None)
        # At least some should survive with relaxed thresholds
        # (not guaranteed with random data, so just check no crash)
        assert isinstance(filtered, list)
