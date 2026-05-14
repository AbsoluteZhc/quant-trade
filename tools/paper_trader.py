"""tools/paper_trader.py — Paper trading scheduler.

Each tick:
  1. Fetch OHLCV + derivatives via MarketCollector
  2. Clean data, compute features
  3. Run walk-forward backtest (factor IC weighting)
  4. Filter signals through RiskGate
  5. Write passing signals to signal.jsonl + signal.ready (overwrite mode)

Usage:
  python tools/paper_trader.py --once              # single tick
  python tools/paper_trader.py                     # loop every tick_interval_seconds
  python tools/paper_trader.py --config path.yaml  # custom config
"""
import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

# Ensure quant package is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "quant"))

from contracts import Signal
from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.cleaner import Cleaner
from data_hub.features.preprocessing import compute_features
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler
from factor_studio.backtest.walk_forward import WalkForwardBacktester
from risk_gate.gate import RiskGate

CST = timezone(timedelta(hours=8))

DEFAULT_CONFIG = str(PROJECT_ROOT / "quant" / "config" / "paper_trading.yaml")
RISK_CONFIG = str(PROJECT_ROOT / "quant" / "config" / "risk" / "default.yaml")
CLEANER_CONFIG = {"dedup": {"method": "keep_last"}, "missing": {"method": "forward_fill", "max_fill_gap": 5}}


def now_cst() -> str:
    """Current time formatted in CST (Asia/Shanghai)."""
    return datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def log(msg: str) -> None:
    print(f"[{now_cst()}] {msg}", flush=True)


def fetch_frame(cfg: dict) -> pd.DataFrame:
    """Fetch OHLCV + derivatives, clean, merge, compute features."""
    symbol = cfg["symbol"]
    timeframe = cfg["timeframe"]
    exchange = cfg["exchange"]
    period_days = int(cfg["data_period"].replace("d", ""))

    now_utc = datetime.now(timezone.utc)
    start = now_utc - timedelta(days=period_days)

    # Strip tzinfo for MarketCollector (expects naive UTC)
    start_naive = start.replace(tzinfo=None)
    end_naive = now_utc.replace(tzinfo=None)

    log(f"Fetching {symbol} {timeframe} from {start_naive} to {end_naive}")
    collector = MarketCollector(exchange=exchange)

    # OHLCV
    ohlcv_rows = collector.fetch_ohlcv(symbol, timeframe, start_naive, end_naive)
    if not ohlcv_rows:
        raise RuntimeError(f"No OHLCV data returned for {symbol}")
    log(f"  OHLCV: {len(ohlcv_rows)} candles")

    # Clean
    cleaner = Cleaner(CLEANER_CONFIG)
    ohlcv_rows = cleaner.clean(ohlcv_rows)

    # Build DataFrame
    df = pd.DataFrame([{
        "timestamp": r.timestamp,
        "symbol": r.symbol,
        "open": r.open,
        "high": r.high,
        "low": r.low,
        "close": r.close,
        "volume": r.volume,
    } for r in ohlcv_rows])

    # Derivatives: funding rate + OI
    try:
        fr_rows = collector.fetch_funding_rate_history(symbol, start_naive, end_naive)
        oi_rows = collector.fetch_open_interest_history(symbol, timeframe, start_naive, end_naive)
        log(f"  Funding: {len(fr_rows)} rows, OI: {len(oi_rows)} rows")

        if fr_rows:
            fr_df = pd.DataFrame([{"timestamp": r.timestamp, "funding_rate": r.funding_rate} for r in fr_rows])
            fr_df = fr_df.sort_values("timestamp")
            df = pd.merge_asof(df.sort_values("timestamp"), fr_df, on="timestamp", direction="backward")
        else:
            df["funding_rate"] = 0.0

        if oi_rows:
            oi_df = pd.DataFrame([{"timestamp": r.timestamp, "open_interest": r.open_interest} for r in oi_rows])
            oi_df = oi_df.sort_values("timestamp")
            df = pd.merge_asof(df.sort_values("timestamp"), oi_df, on="timestamp", direction="backward")
        else:
            df["open_interest"] = 0.0
    except Exception as e:
        log(f"  Derivatives fetch failed ({e}), using zeros")
        df["funding_rate"] = 0.0
        df["open_interest"] = 0.0

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Compute features
    df = compute_features(df)
    log(f"  Features computed. DataFrame shape: {df.shape}")
    return df


def generate_signals(df: pd.DataFrame, cfg: dict) -> list[Signal]:
    """Load factors, run walk-forward, filter through RiskGate."""
    strategy = cfg["strategy"]
    train_window = cfg["train_window"]
    test_window = cfg["test_window"]
    min_strength = cfg["min_strength"]
    timeframe = cfg["timeframe"]

    # Load and compile factors
    loader = FactorLoader()
    factors = loader.load(strategy)
    log(f"  Loaded {len(factors)} factors from {strategy}.yaml")

    # Filter to factors whose required columns exist in df
    compiler = FactorCompiler()
    usable_factors = []
    for fd in factors:
        try:
            compiler.compile(fd)  # test compilation
            usable_factors.append(fd)
        except Exception as e:
            log(f"  Skipping factor {fd.name}: {e}")
    log(f"  Usable factors: {len(usable_factors)}/{len(factors)}")

    if not usable_factors:
        log("  No usable factors, skipping signal generation")
        return []

    # Walk-forward backtest
    backtester = WalkForwardBacktester(
        train_window=train_window,
        test_window=test_window,
        step=test_window,
        min_strength=min_strength,
        strategy=strategy,
        timeframe=timeframe,
        mode=cfg.get("mode", "spot"),
        exit_threshold=cfg.get("exit_threshold", 0.1),
    )
    signals = backtester.run(df, usable_factors)
    log(f"  Walk-forward produced {len(signals)} raw signals")

    if not signals:
        return []

    # Filter through RiskGate
    gate = RiskGate(config_path=RISK_CONFIG)
    passed = []
    for sig in signals:
        result = gate.check(sig)
        if result.passed:
            passed.append(sig)
    log(f"  RiskGate passed: {len(passed)}/{len(signals)}")
    return passed


def write_signals(signals: list[Signal], cfg: dict) -> Path:
    """Write signals to signal.jsonl + signal.ready (overwrite mode)."""
    signals_dir = Path(cfg.get("signals_dir", "user_data/signals"))
    if not signals_dir.is_absolute():
        signals_dir = PROJECT_ROOT / signals_dir
    signals_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = signals_dir / "signal.jsonl"
    ready_path = signals_dir / "signal.ready"

    # Remove stale ready flag
    if ready_path.exists():
        ready_path.unlink()

    # Write JSONL (overwrite)
    with open(jsonl_path, "w") as f:
        for sig in signals:
            f.write(json.dumps(sig.to_json()) + "\n")

    # Write ready flag
    ready_path.write_text(datetime.now(CST).isoformat())
    log(f"  Wrote {len(signals)} signals to {jsonl_path}")
    return jsonl_path


def tick(cfg: dict) -> None:
    """Execute one full cycle: fetch -> signals -> write."""
    log("=== Tick start ===")
    try:
        df = fetch_frame(cfg)
        signals = generate_signals(df, cfg)
        if signals:
            write_signals(signals, cfg)
        else:
            log("  No signals to write this tick")
        log("=== Tick complete ===")
    except Exception as e:
        log(f"ERROR in tick: {e}")
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Paper trading scheduler")
    parser.add_argument("--once", action="store_true", help="Run a single tick then exit")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    interval = cfg.get("tick_interval_seconds", 900)

    log(f"Paper trader starting | config={args.config} | interval={interval}s | once={args.once}")
    log(f"Symbol: {cfg['symbol']} | Timeframe: {cfg['timeframe']} | Strategy: {cfg['strategy']}")

    if args.once:
        tick(cfg)
    else:
        while True:
            tick(cfg)
            log(f"Sleeping {interval}s until next tick...")
            time.sleep(interval)


if __name__ == "__main__":
    main()
