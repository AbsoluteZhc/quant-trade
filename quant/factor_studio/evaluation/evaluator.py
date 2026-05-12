"""factor_studio/evaluation/evaluator.py"""
import pandas as pd
from contracts import FactorValue


class FactorEvaluator:
    def compute_ic(self, factor_values: list[FactorValue], forward_returns: pd.Series) -> float:
        """Pearson correlation between factor value and forward returns."""
        fv_series = pd.Series([fv.value for fv in factor_values])
        return fv_series.corr(forward_returns)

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
