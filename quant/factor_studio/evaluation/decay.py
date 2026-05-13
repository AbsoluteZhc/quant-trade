"""factor_studio/evaluation/decay.py — IC as a function of forward horizon."""
import pandas as pd
from contracts import FactorValue


def compute_ic_decay(
    factor_values: list[FactorValue],
    prices: pd.Series,
    horizons: list[int],
) -> dict[int, float]:
    """Compute Pearson IC at each forward horizon h (bars).

    prices: Series indexed by timestamp, same length and order as factor_values.
    horizons: list of bar counts, e.g. [1, 4, 12, 24, 48].
    """
    n = len(factor_values)
    if any(h >= n for h in horizons):
        raise ValueError(f"horizon {max(horizons)} >= data length {n}")
    fv = pd.Series([v.value for v in factor_values])
    out: dict[int, float] = {}
    for h in horizons:
        fwd_ret = prices.pct_change(h).shift(-h).reset_index(drop=True)
        ic = fv.corr(fwd_ret)
        out[h] = float(ic) if pd.notna(ic) else float("nan")
    return out
