"""factor_studio/mining/lgbm_ranker.py — LightGBM feature importance ranking."""
import numpy as np
import pandas as pd
import lightgbm as lgb


def rank_features(
    df: pd.DataFrame,
    forward_returns: pd.Series,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Rank features by LightGBM importance (gain).

    Args:
        df: DataFrame where each column is a feature.
        forward_returns: Series of forward returns (same length as df).
        top_n: number of top features to return.

    Returns:
        List of (feature_name, importance) sorted descending by importance.
    """
    feature_names = list(df.columns)
    X = df.values.astype(np.float64)
    y = forward_returns.values.astype(np.float64)

    mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X_clean = X[mask]
    y_clean = y[mask]

    if len(X_clean) < 50:
        raise ValueError(f"Too few valid samples after NaN removal: {len(X_clean)}")

    dataset = lgb.Dataset(X_clean, label=y_clean, feature_name=feature_names)
    params = {
        "objective": "regression",
        "metric": "mae",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": 42,
    }
    model = lgb.train(params, dataset, num_boost_round=100)

    importance = model.feature_importance(importance_type="gain")
    pairs = list(zip(feature_names, [float(v) for v in importance]))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_n]
