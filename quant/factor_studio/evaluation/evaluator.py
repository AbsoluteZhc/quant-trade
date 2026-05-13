"""factor_studio/evaluation/evaluator.py"""
import warnings
import numpy as np
import pandas as pd
from contracts import FactorValue


class FactorEvaluator:
    def compute_ic(self, factor_values: list[FactorValue], forward_returns: pd.Series) -> float:
        """Pearson correlation between factor value and forward returns."""
        fv_series = pd.Series([fv.value for fv in factor_values])
        ic = fv_series.corr(forward_returns)
        if pd.isna(ic):
            raise ValueError("IC is NaN — check for all-NaN factor values or forward returns")
        note = self._sample_size_note(len(factor_values))
        if "caution" in note:
            warnings.warn(note)
        return ic

    def compute_rank_ic(self, factor_values: list[FactorValue], forward_returns: pd.Series) -> float:
        """Spearman (rank) correlation."""
        fv_series = pd.Series([fv.value for fv in factor_values])
        return fv_series.corr(forward_returns, method="spearman")

    def quantile_returns(self, factor_values: list[FactorValue], returns: pd.Series, n_quantiles: int = 5) -> dict:
        """Compute mean forward return per factor quantile."""
        fv_series = pd.Series([fv.value for fv in factor_values])
        quantiles = pd.qcut(fv_series, n_quantiles, labels=False, duplicates="drop")
        result = {}
        for q in range(n_quantiles):
            mask = quantiles == q
            if mask.sum() > 0:
                result[f"q{q+1}_mean_return"] = float(returns[mask].mean())
                result[f"q{q+1}_count"] = int(mask.sum())
        return result

    def _sample_size_note(self, n: int) -> str:
        min_samples = 30
        if n < min_samples:
            return f"n={n} — insufficient sample (min {min_samples}), proceed with caution"
        return f"n={n} — adequate sample"

    def compute_ir(self, periods: list[tuple[list[FactorValue], pd.Series]]) -> float:
        """Information Ratio = mean(IC across periods) / stddev(IC across periods).

        Input: list of (factor_values, forward_returns) per period.
        """
        if len(periods) < 2:
            raise ValueError("IR requires at least 2 periods")
        ics = []
        for fvs, rets in periods:
            fv_series = pd.Series([fv.value for fv in fvs])
            ic = fv_series.corr(rets)
            if pd.notna(ic):
                ics.append(ic)
        if len(ics) < 2:
            raise ValueError("IR requires at least 2 valid IC periods (got <2 non-NaN)")
        mean = float(np.mean(ics))
        std = float(np.std(ics, ddof=1))
        if std < 1e-12:
            return float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0
        return mean / std
