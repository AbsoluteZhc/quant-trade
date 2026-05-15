"""tools/dashboard_data.py — data loading layer for the dashboard."""
import sys
import os
import json
import glob
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

import numpy as np
import pandas as pd


OUTPUT_DIR = Path(__file__).parent / "output"


def list_cached_results() -> list[Path]:
    """Return all factor_eval JSON files sorted newest-first."""
    files = sorted(OUTPUT_DIR.glob("factor_eval_*.json"), reverse=True)
    return files


def load_cached(path: Path) -> list[dict]:
    """Load a factor_eval JSON result file."""
    with open(path) as f:
        return json.load(f)


def results_to_summary_df(results: list[dict]) -> pd.DataFrame:
    """Convert list of factor result dicts to a flat summary DataFrame."""
    rows = []
    for r in results:
        row = {
            "factor": r["name"],
            "formula": r.get("formula", ""),
            "n": r.get("n", 0),
            "ic": r.get("ic", float("nan")),
            "rank_ic": r.get("rank_ic", float("nan")),
            "ir": r.get("ir", float("nan")),
        }
        stab = r.get("stability", {})
        row["sign_consistency"] = stab.get("same_sign_fraction", float("nan"))
        row["ic_std"] = stab.get("ic_std", float("nan"))
        row["n_windows"] = stab.get("n_windows", 0)
        regime = r.get("regime_ic", {})
        for regime_name in ("bull", "ranging", "bear"):
            row[f"ic_{regime_name}"] = regime.get(regime_name, {}).get("ic", float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def results_to_decay_df(results: list[dict]) -> pd.DataFrame:
    """Convert decay data to long-form DataFrame for plotting."""
    rows = []
    for r in results:
        decay = r.get("decay", {})
        for horizon, ic_val in decay.items():
            rows.append({"factor": r["name"], "horizon": int(horizon), "ic": ic_val})
    return pd.DataFrame(rows)


def run_live_eval(symbol: str, timeframe: str, period: str,
                   strategy: str = "pump_coin_factors",
                   exchange: str = "binance",
                   proxies: dict | None = None) -> list[dict]:
    """Run factor evaluation inline and return results list."""
    from datetime import timedelta
    from dataclasses import asdict

    from data_hub.collectors.market import MarketCollector
    from data_hub.pipeline.cleaner import Cleaner
    from data_hub.features.preprocessing import compute_features
    from factor_studio.library.loader import FactorLoader
    from factor_studio.library.compiler import FactorCompiler
    from factor_studio.evaluation.evaluator import FactorEvaluator
    from factor_studio.evaluation.decay import compute_ic_decay
    from factor_studio.evaluation.stability import rolling_ic_stability

    def _parse_period(p: str) -> timedelta:
        unit = p[-1].lower()
        n = int(p[:-1])
        mapping = {"h": timedelta(hours=n), "d": timedelta(days=n)}
        if unit not in mapping:
            raise ValueError(f"Unsupported period unit '{unit}' in '{p}'. Use 'h' (hours) or 'd' (days).")
        return mapping[unit]

    # Try proxy first, fallback to direct
    rows = None
    if proxies:
        try:
            collector = MarketCollector(exchange=exchange, proxies=proxies)
            end = datetime.now(timezone.utc)
            start = end - _parse_period(period)
            rows = collector.fetch_ohlcv(symbol, timeframe, start, end)
        except Exception:
            rows = None
    if not rows:
        collector = MarketCollector(exchange=exchange)
        end = datetime.now(timezone.utc)
        start = end - _parse_period(period)
        rows = collector.fetch_ohlcv(symbol, timeframe, start, end)
    if not rows:
        return []

    cleaner = Cleaner({"dedup": {"method": "keep_last"},
                        "missing": {"method": "forward_fill", "max_fill_gap": 5},
                        "outlier": {"method": "flag_not_drop", "sigma": 6}})
    cleaned = cleaner.clean(rows)
    df = pd.DataFrame([asdict(r) for r in cleaned])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Derivatives
    try:
        fr_rows = collector.fetch_funding_rate_history(symbol, start, end)
        fr_df = pd.DataFrame([asdict(r) for r in fr_rows])[["timestamp", "funding_rate"]]
        fr_df["timestamp"] = pd.to_datetime(fr_df["timestamp"])
        fr_df = fr_df.set_index("timestamp").sort_index()
        ts_idx = pd.DatetimeIndex(df["timestamp"])
        df["funding_rate"] = fr_df.reindex(ts_idx.union(fr_df.index)).sort_index().ffill().reindex(ts_idx)["funding_rate"].fillna(0).values
    except Exception:
        df["funding_rate"] = 0.0

    try:
        oi_rows = collector.fetch_open_interest_history(symbol, timeframe, start, end)
        oi_df = pd.DataFrame([asdict(r) for r in oi_rows])[["timestamp", "open_interest"]]
        oi_df["timestamp"] = pd.to_datetime(oi_df["timestamp"])
        oi_df = oi_df.set_index("timestamp").sort_index()
        ts_idx = pd.DatetimeIndex(df["timestamp"])
        df["open_interest"] = oi_df.reindex(ts_idx.union(oi_df.index)).sort_index().ffill().reindex(ts_idx)["open_interest"].fillna(0).values
    except Exception:
        df["open_interest"] = 0.0

    df = compute_features(df)
    prices = df["close"].reset_index(drop=True)
    fwd_rets = prices.pct_change(1).shift(-1).reset_index(drop=True)

    loader = FactorLoader()
    factors = loader.load(strategy)
    compiler = FactorCompiler()
    evaluator = FactorEvaluator()
    results = []

    for fd in factors:
        try:
            fn = compiler.compile(fd)
            fvs = fn(df)
            valid_idx = [i for i, v in enumerate(fvs) if not np.isnan(v.value)]
            if len(valid_idx) < 50:
                continue
            fvs_v = [fvs[i] for i in valid_idx]
            fwd_v = fwd_rets.iloc[valid_idx].reset_index(drop=True)
            prices_v = prices.iloc[valid_idx].reset_index(drop=True)

            r = {"name": fd.name, "formula": fd.formula, "n": len(fvs_v)}
            try:
                r["ic"] = round(evaluator.compute_ic(fvs_v, fwd_v), 4)
                r["rank_ic"] = round(evaluator.compute_rank_ic(fvs_v, fwd_v), 4)
            except Exception:
                r["ic"] = r["rank_ic"] = float("nan")

            n_periods = 5
            seg = len(fvs_v) // n_periods
            try:
                periods = [(fvs_v[i*seg:(i+1)*seg],
                            fwd_v.iloc[i*seg:(i+1)*seg].reset_index(drop=True))
                           for i in range(n_periods)]
                r["ir"] = round(evaluator.compute_ir(periods), 4)
            except Exception:
                r["ir"] = float("nan")

            try:
                decay = compute_ic_decay(fvs_v, prices_v, horizons=[1, 4, 12, 24, 48])
                r["decay"] = {h: round(v, 4) for h, v in decay.items()}
            except Exception:
                r["decay"] = {}

            try:
                window = min(200, len(fvs_v) // 3)
                step = max(window // 5, 1)
                stats = rolling_ic_stability(fvs_v, fwd_v, window=window, step=step)
                r["stability"] = {k: round(v, 4) if isinstance(v, float) else v
                                   for k, v in stats.items()}
            except Exception:
                r["stability"] = {}

            try:
                regime = evaluator.compute_multi_regime_ic(fvs_v, fwd_v, prices_v, regime_window=24)
                r["regime_ic"] = {k: {"ic": round(v["ic"], 4), "n": v["n"]}
                                   for k, v in regime.items()}
            except Exception:
                r["regime_ic"] = {}

            results.append(r)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                "Factor '%s' failed during evaluation: %s", fd.name, exc, exc_info=True
            )
            continue

    return results


def load_latest_signals(signals_dir: Path = None) -> pd.DataFrame:
    """Load the most recent signal JSONL from user_data/signals/."""
    if signals_dir is None:
        signals_dir = Path(__file__).parent.parent / "user_data" / "signals"

    jsonl_files = sorted(signals_dir.glob("signals_*.jsonl"), reverse=True)
    legacy = signals_dir / "signal.jsonl"

    target = jsonl_files[0] if jsonl_files else (legacy if legacy.exists() else None)
    if target is None:
        return pd.DataFrame()

    rows = []
    with open(target) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["timestamp_cst"] = df["timestamp"].dt.tz_convert("Asia/Shanghai")
    return df.sort_values("timestamp", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    files = list_cached_results()
    if not files:
        print("No cached results found. Run: python tools/factor_eval.py --save")
    else:
        print(f"Found {len(files)} cached result(s). Latest: {files[0].name}")
        results = load_cached(files[0])
        df = results_to_summary_df(results)
        print(df.to_string(index=False))

    print("\nSignal log:")
    sig_df = load_latest_signals()
    if sig_df.empty:
        print("No signals found.")
    else:
        print(f"{len(sig_df)} signals loaded.")
        print(sig_df[["timestamp_cst", "symbol", "signal", "strength"]].head(5).to_string(index=False))
