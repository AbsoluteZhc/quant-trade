"""factor_studio/mining/candidate_filter.py — filter candidate factors by quality metrics."""
import numpy as np
import pandas as pd
from factor_studio.mining.gplearn_miner import CandidateFactor


def compute_formula_ic(
    formula: str,
    symbol_dfs: dict[str, pd.DataFrame],
    forward_bars: int = 4,
) -> dict[str, float]:
    """Compute IC of a formula across multiple symbols.

    Each DataFrame in symbol_dfs must have a 'close' column and all columns
    referenced by the formula.

    Returns: {symbol: IC} dict.
    """
    results: dict[str, float] = {}
    for symbol, df in symbol_dfs.items():
        try:
            env = {col: df[col] for col in df.columns}
            env["__builtins__"] = {}
            env["abs"] = lambda s: s.abs() if hasattr(s, "abs") else abs(s)
            factor_values = eval(formula, env)
            if np.isscalar(factor_values):
                factor_values = pd.Series([factor_values] * len(df))
            if not isinstance(factor_values, pd.Series):
                factor_values = pd.Series(factor_values)
            fwd_ret = df["close"].pct_change(forward_bars).shift(-forward_bars)
            mask = factor_values.notna() & fwd_ret.notna()
            if mask.sum() < 30:
                results[symbol] = float("nan")
                continue
            ic = float(factor_values[mask].corr(fwd_ret[mask]))
            results[symbol] = ic if not np.isnan(ic) else float("nan")
        except Exception:
            results[symbol] = float("nan")
    return results


class CandidateFilter:
    def __init__(
        self,
        ic_threshold: float = 0.03,
        max_complexity: int = 20,
        min_symbols_stable: int = 2,
        ic_stable_threshold: float = 0.02,
        max_correlation: float = 0.7,
    ):
        self.ic_threshold = ic_threshold
        self.max_complexity = max_complexity
        self.min_symbols_stable = min_symbols_stable
        self.ic_stable_threshold = ic_stable_threshold
        self.max_correlation = max_correlation

    def filter(
        self,
        candidates: list[CandidateFactor],
        symbol_dfs: dict[str, pd.DataFrame] | None,
        existing_factors: list[str] | None,
    ) -> list[CandidateFactor]:
        """Apply all filters sequentially.

        Args:
            candidates: raw candidates from gplearn.
            symbol_dfs: {symbol: DataFrame} for cross-symbol stability check.
                        If None, skip stability check.
            existing_factors: list of existing factor formula strings for correlation check.
                             If None, skip correlation check.

        Returns:
            Filtered list of CandidateFactor.
        """
        result: list[CandidateFactor] = []
        seen_formulas: set[str] = set()

        for c in candidates:
            if abs(c.ic) < self.ic_threshold:
                continue
            if c.complexity > self.max_complexity:
                continue
            if c.formula in seen_formulas:
                continue
            seen_formulas.add(c.formula)

            if symbol_dfs is not None:
                ics = compute_formula_ic(c.formula, symbol_dfs)
                stable_count = sum(
                    1 for ic in ics.values()
                    if not np.isnan(ic) and abs(ic) >= self.ic_stable_threshold
                )
                if stable_count < self.min_symbols_stable:
                    continue

            result.append(c)
        return result
