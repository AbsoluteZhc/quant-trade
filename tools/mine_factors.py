#!/usr/bin/env python3
"""tools/mine_factors.py — Auto factor mining CLI.

Usage:
    python tools/mine_factors.py
    python tools/mine_factors.py --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT
    python tools/mine_factors.py --days 30 --n-programs 50 --top-features 10
    python tools/mine_factors.py --generations 30 --population 1000

Pipeline:
  1. Fetch OHLCV + derivatives for each symbol (via MarketCollector)
  2. Compute features (via compute_features)
  3. LightGBM ranks feature importance → top N features
  4. gplearn evolves symbolic formulas from top features
  5. Filter: IC threshold + complexity + cross-symbol stability
  6. Write YAML draft to tools/output/candidate_factors_YYYYMMDD_HHMMSS.yaml
"""
import sys
import os
import argparse
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "quant"))

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Auto factor mining engine")
    p.add_argument("--symbols", nargs="+", default=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"])
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--days", type=int, default=60, help="Days of history to fetch")
    p.add_argument("--exchange", default="binance")
    p.add_argument("--top-features", type=int, default=10, help="Top N features from LightGBM")
    p.add_argument("--n-programs", type=int, default=20, help="Number of gplearn programs")
    p.add_argument("--generations", type=int, default=20, help="gplearn generations")
    p.add_argument("--population", type=int, default=500, help="gplearn population size")
    p.add_argument("--ic-threshold", type=float, default=0.03)
    p.add_argument("--max-complexity", type=int, default=30)
    p.add_argument("--forward-bars", type=int, default=4, help="Forward return horizon (bars)")
    return p.parse_args()


def fetch_data(symbol: str, timeframe: str, days: int, exchange: str) -> pd.DataFrame:
    """Fetch OHLCV via MarketCollector and compute features."""
    from data_hub.collectors.market import MarketCollector
    from data_hub.features.preprocessing import compute_features

    collector = MarketCollector(exchange=exchange)
    until = datetime.utcnow()
    since = until - timedelta(days=days)
    rows = collector.fetch_ohlcv(symbol=symbol, timeframe=timeframe, since=since, until=until)

    df = pd.DataFrame([r.__dict__ for r in rows])
    if df.empty:
        raise ValueError(f"No data fetched for {symbol}")

    df = compute_features(df)

    # Add derivatives if available
    try:
        deriv_rows = collector.fetch_funding_rate_history(symbol=symbol, since=since)
        if deriv_rows:
            deriv_df = pd.DataFrame([r.__dict__ for r in deriv_rows])
            deriv_df = deriv_df[["timestamp", "funding_rate", "open_interest"]]
            df = df.merge(deriv_df, on="timestamp", how="left")
            df["funding_rate"] = df["funding_rate"].ffill()
            df["open_interest"] = df["open_interest"].ffill()
    except Exception:
        pass

    return df


def run_pipeline(args):
    from factor_studio.mining.lgbm_ranker import rank_features
    from factor_studio.mining.gplearn_miner import SymbolicMiner
    from factor_studio.mining.candidate_filter import CandidateFilter, compute_formula_ic

    print(f"=== Auto Factor Mining ===")
    print(f"Symbols: {args.symbols}")
    print(f"Timeframe: {args.timeframe}, Days: {args.days}")
    print(f"Forward horizon: {args.forward_bars} bars")
    print()

    # Step 1: Fetch data for all symbols
    symbol_dfs: dict[str, pd.DataFrame] = {}
    for sym in args.symbols:
        print(f"Fetching {sym}...")
        try:
            symbol_dfs[sym] = fetch_data(sym, args.timeframe, args.days, args.exchange)
            print(f"  {len(symbol_dfs[sym])} rows")
        except Exception as e:
            print(f"  SKIP: {e}")

    if not symbol_dfs:
        print("ERROR: No data fetched for any symbol.")
        sys.exit(1)

    # Use first symbol as primary for mining
    primary_sym = args.symbols[0]
    df = symbol_dfs[primary_sym]

    # Step 2: Prepare features and target
    feature_cols = [c for c in df.columns if c not in
                    ("timestamp", "symbol", "exchange", "timeframe", "open", "high", "low", "close", "volume")]
    X = df[feature_cols].copy()
    forward_returns = df["close"].pct_change(args.forward_bars).shift(-args.forward_bars)

    # Step 3: LightGBM feature ranking
    print(f"\n--- LightGBM Feature Ranking ---")
    ranked = rank_features(X, forward_returns, top_n=args.top_features)
    print(f"Top {args.top_features} features:")
    for name, imp in ranked:
        print(f"  {name:25s} importance={imp:.4f}")

    top_feature_names = [r[0] for r in ranked]
    X_top = X[top_feature_names]

    # Step 4: gplearn symbolic mining
    print(f"\n--- gplearn Symbolic Mining ---")
    print(f"Generations={args.generations}, Population={args.population}, Programs={args.n_programs}")
    miner = SymbolicMiner(
        generations=args.generations,
        population_size=args.population,
        n_programs=args.n_programs,
    )
    candidates = miner.mine(X_top, forward_returns)
    print(f"Raw candidates: {len(candidates)}")

    # Step 5: Filter
    print(f"\n--- Filtering ---")
    filt = CandidateFilter(
        ic_threshold=args.ic_threshold,
        max_complexity=args.max_complexity,
        min_symbols_stable=2 if len(symbol_dfs) >= 3 else 1,
    )
    # Prepare symbol_dfs with only top features for stability check
    stability_dfs = {}
    for sym, sdf in symbol_dfs.items():
        cols_available = [c for c in top_feature_names if c in sdf.columns]
        if "close" in sdf.columns and len(cols_available) > 0:
            stability_dfs[sym] = sdf[cols_available + ["close"]]

    filtered = filt.filter(
        candidates,
        symbol_dfs=stability_dfs if len(stability_dfs) >= 2 else None,
        existing_factors=None,
    )
    print(f"After filter: {len(filtered)} candidates")

    if not filtered:
        print("\nNo candidates survived filtering. Try:")
        print("  --ic-threshold 0.02 (lower threshold)")
        print("  --generations 30 (more evolution)")
        print("  --population 1000 (larger population)")
        return

    # Step 6: Write YAML draft
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"candidate_factors_{ts}.yaml"

    lines = [
        f"# Auto-mined factor candidates — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} CST",
        f"# Primary symbol: {primary_sym}, {args.days} days, {args.timeframe}",
        f"# Forward horizon: {args.forward_bars} bars",
        f"# REVIEW REQUIRED before adding to pump_coin_factors.yaml",
        f"#",
        f"# To promote a candidate: copy its entry to",
        f"#   quant/factor_studio/library/pump_coin_factors.yaml",
        f"# Then fill in a proper economic_rationale and category.",
        "",
        "strategy: pump_coin_detector_candidates",
        "version: 1",
        "factors:",
    ]

    for i, c in enumerate(filtered, 1):
        # Compute cross-symbol ICs for the report
        if stability_dfs:
            ics = compute_formula_ic(c.formula, stability_dfs)
            ic_report = ", ".join(f"{sym.split('/')[0]}={ic:.3f}" for sym, ic in ics.items())
        else:
            ic_report = f"primary={c.ic:.3f}"

        lines.extend([
            f"",
            f"  - name: mined_{i:03d}",
            f"    economic_rationale: >",
            f"      Auto-mined. IC: {ic_report}. Complexity: {c.complexity} nodes.",
            f"      gplearn formula: {c.formula_gplearn}",
            f"      REVIEW: assign economic rationale before promoting.",
            f"    formula: {c.formula}",
            f"    params: {{}}",
            f"    category: momentum  # TODO: assign correct category after review",
        ])

    output_path.write_text("\n".join(lines) + "\n")
    print(f"\n=== Results written to {output_path} ===")
    print(f"\nTop 5 candidates:")
    for c in filtered[:5]:
        print(f"  IC={c.ic:+.4f}  complexity={c.complexity:2d}  {c.formula}")


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
