"""data_hub/features/preprocessing.py — config-driven feature engine."""
import pandas as pd
import numpy as np
from data_hub.features.config_loader import load_features_config


EPSILON = 1e-10


def _apply(df: pd.DataFrame, spec: dict) -> pd.Series:
    kind = spec["kind"]
    name = spec["name"]

    if kind == "pct_change":
        return df[spec["source"]].pct_change(spec["window"])
    if kind == "rolling_mean":
        return df[spec["source"]].rolling(spec["window"]).mean()
    if kind == "rolling_std":
        return df[spec["source"]].rolling(spec["window"]).std()
    if kind == "rolling_max":
        return df[spec["source"]].rolling(spec["window"]).max()
    if kind == "rolling_min":
        return df[spec["source"]].rolling(spec["window"]).min()
    if kind == "rolling_zscore":
        s = df[spec["source"]]
        w = spec["window"]
        return (s - s.rolling(w).mean()) / (s.rolling(w).std() + EPSILON)
    if kind == "ratio":
        return df[spec["numerator"]] / (df[spec["denominator"]] + EPSILON)
    if kind == "price_position":
        high = df[spec["high_col"]]
        low = df[spec["low_col"]]
        close = df[spec["close_col"]]
        return (close - low) / (high - low + EPSILON)
    if kind == "rsi":
        s = df[spec["source"]]
        w = spec["window"]
        delta = s.diff()
        gain = delta.clip(lower=0).rolling(w).mean()
        loss = (-delta.clip(upper=0)).rolling(w).mean()
        rs = gain / (loss + EPSILON)
        return 100 - 100 / (1 + rs)
    if kind == "atr":
        h = df["high"]
        l = df["low"]
        c = df["close"].shift(1)
        tr = pd.concat([h - l, (h - c).abs(), (l - c).abs()], axis=1).max(axis=1)
        return tr.rolling(spec["window"]).mean()
    if kind == "rolling_corr":
        return df[spec["source_a"]].rolling(spec["window"]).corr(df[spec["source_b"]])
    if kind == "slope":
        s = df[spec["source"]]
        w = spec["window"]
        x = np.arange(w, dtype=float)
        x -= x.mean()
        denom = (x * x).sum()
        return s.rolling(w).apply(lambda y: (x * (y - y.mean())).sum() / denom, raw=True)
    if kind == "obv":
        sign = np.sign(df["close"].diff()).fillna(0)
        return (df["volume"] * sign).cumsum()
    if kind == "diff":
        return df[spec["source"]].diff(spec.get("window", 1))
    if kind == "multiply":
        return df[spec["source_a"]] * df[spec["source_b"]]
    if kind == "sign":
        return np.sign(df[spec["source"]])
    if kind == "kmid":
        # (close - open) / open  — candle body strength
        return (df[spec["close_col"]] - df[spec["open_col"]]) / (df[spec["open_col"]] + EPSILON)
    if kind == "klen":
        # (high - low) / open  — candle amplitude
        return (df[spec["high_col"]] - df[spec["low_col"]]) / (df[spec["open_col"]] + EPSILON)
    if kind == "kup":
        # (high - max(open,close)) / open  — upper shadow ratio
        return (df[spec["high_col"]] - df[[spec["open_col"], spec["close_col"]]].max(axis=1)) / (df[spec["open_col"]] + EPSILON)
    if kind == "klow":
        # (min(open,close) - low) / open  — lower shadow ratio
        return (df[[spec["open_col"], spec["close_col"]]].min(axis=1) - df[spec["low_col"]]) / (df[spec["open_col"]] + EPSILON)
    if kind == "ema":
        # Exponential Moving Average
        return df[spec["source"]].ewm(span=spec["window"], adjust=False).mean()
    if kind == "macd":
        # Returns dict: macd_dif, macd_dea, macd_hist
        fast = spec.get("fast", 12)
        slow = spec.get("slow", 26)
        signal_w = spec.get("signal", 9)
        close = df[spec["source"]]
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=signal_w, adjust=False).mean()
        hist = 2 * (dif - dea)
        return {"macd_dif": dif, "macd_dea": dea, "macd_hist": hist}
    if kind == "bollinger":
        # Returns dict: bb_upper, bb_lower, bb_pct_b, bb_bandwidth
        s = df[spec["source"]]
        w = spec["window"]
        n_std = spec.get("n_std", 2)
        middle = s.rolling(w).mean()
        std = s.rolling(w).std()
        upper = middle + n_std * std
        lower = middle - n_std * std
        pct_b = (s - lower) / (upper - lower + EPSILON)
        bandwidth = (upper - lower) / (middle + EPSILON)
        prefix = spec.get("prefix", "bb")
        return {
            f"{prefix}_upper": upper,
            f"{prefix}_lower": lower,
            f"{prefix}_pct_b": pct_b,
            f"{prefix}_bandwidth": bandwidth,
        }
    if kind == "wr":
        # Williams %R: (high_N - close) / (high_N - low_N) * -100
        w = spec["window"]
        high_n = df[spec["high_col"]].rolling(w).max()
        low_n = df[spec["low_col"]].rolling(w).min()
        return (high_n - df[spec["close_col"]]) / (high_n - low_n + EPSILON) * -100
    if kind == "bias":
        # (close / MA_N - 1) * 100  — price deviation from MA
        ma = df[spec["source"]].rolling(spec["window"]).mean()
        return (df[spec["source"]] / (ma + EPSILON) - 1) * 100
    if kind == "adx":
        # Returns dict: adx, adx_pdi, adx_mdi (smoothed Directional Index)
        w = spec.get("window", 14)
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
        atr = tr.ewm(span=w, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(span=w, adjust=False).mean() / (atr + EPSILON)
        minus_di = 100 * minus_dm.ewm(span=w, adjust=False).mean() / (atr + EPSILON)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPSILON)
        adx_val = dx.ewm(span=w, adjust=False).mean()
        prefix = spec.get("prefix", "adx")
        return {
            f"{prefix}": adx_val,
            f"{prefix}_pdi": plus_di,
            f"{prefix}_mdi": minus_di,
        }
    raise ValueError(f"Unknown feature kind: {kind!r} (feature {name!r})")


def compute_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Compute features listed in config (defaults to config/features/default.yaml)."""
    if config is None:
        config = load_features_config()
    out = df.copy()
    for spec in config["features"]:
        # Skip features whose source columns don't exist (e.g., derivatives columns)
        source_keys = ["source", "source_a", "source_b", "numerator", "denominator",
                       "high_col", "low_col", "close_col", "open_col"]
        missing = False
        for key in source_keys:
            if key in spec and spec[key] not in out.columns:
                missing = True
                break
        if missing:
            continue
        result = _apply(out, spec)
        if isinstance(result, dict):
            for sub_name, series in result.items():
                out[sub_name] = series
        else:
            out[spec["name"]] = result
    return out
