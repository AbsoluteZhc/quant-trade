"""factor_studio/evaluation/stability.py — rolling IC stability."""
import numpy as np
import pandas as pd
from contracts import FactorValue


def rolling_ic_stability(
    factor_values: list[FactorValue],
    forward_returns: pd.Series,
    window: int,
    step: int,
) -> dict:
    """Rolling-window IC. Returns {n_windows, ic_mean, ic_std, same_sign_fraction}."""
    n = len(factor_values)
    if window >= n or step < 1:
        raise ValueError(f"window {window} >= n {n} or step {step} < 1")
    fv = pd.Series([v.value for v in factor_values])
    ics: list[float] = []
    for start in range(0, n - window + 1, step):
        end = start + window
        ic = fv.iloc[start:end].corr(forward_returns.iloc[start:end])
        if pd.notna(ic):
            ics.append(float(ic))
    if not ics:
        return {"n_windows": 0, "ic_mean": float("nan"), "ic_std": float("nan"),
                "same_sign_fraction": float("nan")}
    arr = np.array(ics)
    sign_mean = np.sign(arr.mean())
    same_sign = float(np.mean(np.sign(arr) == sign_mean))
    return {
        "n_windows": len(arr),
        "ic_mean": float(arr.mean()),
        "ic_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "same_sign_fraction": same_sign,
    }
