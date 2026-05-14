"""tools/dashboard_backtest.py — backtest runner + result persistence for dashboard.

Runs walk-forward backtest, pairs signals into trades, computes statistics,
and persists results as JSON for the Streamlit dashboard to consume.
"""
import sys
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

# Add quant to path so we can import project modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

from contracts import FactorValue, Signal
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler
from factor_studio.backtest.walk_forward import WalkForwardBacktester

CST = ZoneInfo("Asia/Shanghai")
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "output"
QUANT_DIR = Path(__file__).parent.parent / "quant"
LIBRARY_DIR = QUANT_DIR / "factor_studio" / "library"

# Strategy name → YAML filename (without extension) mapping.
# Strategy name is user-facing; YAML filename is the file in factor_studio/library/.
STRATEGY_TO_YAML = {
    "pump_coin_detector": "pump_coin_factors",
}



def run_backtest(
    df: pd.DataFrame,
    strategy: str,
    symbol: str,
    timeframe: str,
    period: str,
    data_source: str,
    train_window: int = 400,
    test_window: int = 100,
    min_strength: float = 0.2,
) -> dict:
    """Run walk-forward backtest and return structured result dict.

    Args:
        df: DataFrame with OHLCV + features (output of compute_features).
        strategy: Strategy name (maps to YAML file, e.g. "pump_coin_detector").
        symbol: Trading pair symbol.
        timeframe: Candle timeframe (e.g. "15m").
        period: Human-readable period label (e.g. "30d").
        data_source: Where data came from (e.g. "local", "binance").
        train_window: Walk-forward training window size.
        test_window: Walk-forward test window size.
        min_strength: Minimum signal strength threshold.

    Returns:
        Dict with keys: metadata, ohlcv, signals, factor_series, trades.
    """
    # Load factors from YAML
    yaml_name = STRATEGY_TO_YAML.get(strategy, strategy)
    loader = FactorLoader(library_dir=str(LIBRARY_DIR))
    factors = loader.load(yaml_name)

    # Compile factors and compute time-series
    compiler = FactorCompiler()
    factor_series: dict[str, list[float]] = {}
    for fd in factors:
        compiled_fn = compiler.compile(fd)
        fv_list = compiled_fn(df)
        factor_series[fd.name] = [fv.value for fv in fv_list]

    # Run walk-forward backtest
    backtester = WalkForwardBacktester(
        train_window=train_window,
        test_window=test_window,
        step=test_window,
        min_strength=min_strength,
        strategy=strategy,
        timeframe=timeframe,
    )
    signals = backtester.run(df, factors)

    # Convert OHLCV to list of dicts
    ohlcv_records = []
    for _, row in df.iterrows():
        ohlcv_records.append({
            "timestamp": row["timestamp"].isoformat() if hasattr(row["timestamp"], "isoformat") else str(row["timestamp"]),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        })

    # Convert signals to list of dicts
    signal_records = []
    for sig in signals:
        signal_records.append({
            "timestamp": sig.timestamp.isoformat() if hasattr(sig.timestamp, "isoformat") else str(sig.timestamp),
            "signal": sig.signal,
            "strength": sig.strength,
            "factors": sig.factors,
        })

    # Pair signals into trades
    trades = pair_signals_to_trades(signal_records, ohlcv_records)

    # Build metadata
    now = datetime.now(CST)
    metadata = {
        "symbol": symbol,
        "strategy": strategy,
        "timeframe": timeframe,
        "period": period,
        "created_at": now.isoformat(),
        "data_source": data_source,
    }

    return {
        "metadata": metadata,
        "ohlcv": ohlcv_records,
        "signals": signal_records,
        "factor_series": factor_series,
        "trades": trades,
    }


def pair_signals_to_trades(signals: list[dict], ohlcv: list[dict]) -> list[dict]:
    """Pair BUY/OPEN_LONG signals with SELL/CLOSE_LONG/CLOSE_SHORT signals into trades.

    Rules:
    - BUY/OPEN_LONG opens a trade.
    - SELL/CLOSE_LONG/CLOSE_SHORT closes the current open trade.
    - Consecutive opens close the previous trade at the new open's timestamp.
    - Trailing opens at end of data have pnl_pct=None.
    """
    ohlcv_df = pd.DataFrame(ohlcv)
    if ohlcv_df.empty:
        return []

    open_signals = {"BUY", "OPEN_LONG", "OPEN_SHORT"}
    close_signals = {"SELL", "CLOSE_LONG", "CLOSE_SHORT", "CLOSE"}

    trades = []
    current_entry = None

    for sig in signals:
        direction = sig["signal"]
        if direction in open_signals:
            # If there's already an open trade, close it at this timestamp
            if current_entry is not None:
                trade = _close_trade(current_entry, sig["timestamp"], ohlcv_df)
                if trade is not None:
                    trades.append(trade)
            current_entry = sig
        elif direction in close_signals:
            if current_entry is not None:
                trade = _close_trade(current_entry, sig["timestamp"], ohlcv_df)
                if trade is not None:
                    trades.append(trade)
                current_entry = None

    # Trailing open trade at end — mark with pnl_pct=None
    if current_entry is not None:
        trades.append({
            "entry_time": current_entry["timestamp"],
            "exit_time": None,
            "direction": "LONG" if current_entry["signal"] in {"BUY", "OPEN_LONG"} else "SHORT",
            "entry_price": None,
            "exit_price": None,
            "pnl_pct": None,
        })

    return trades


def _close_trade(entry: dict, exit_ts: str, ohlcv_df: pd.DataFrame) -> dict | None:
    """Close a trade by finding entry/exit prices from OHLCV.

    Uses close price at the matching (or nearest) timestamp.
    PnL: (exit-entry)/entry for LONG, (entry-exit)/entry for SHORT.
    """
    entry_ts = entry["timestamp"]
    direction = "LONG" if entry["signal"] in {"BUY", "OPEN_LONG"} else "SHORT"

    entry_price = _find_price_at(entry_ts, ohlcv_df)
    exit_price = _find_price_at(exit_ts, ohlcv_df)

    if entry_price is None or exit_price is None:
        return None

    if direction == "LONG":
        pnl_pct = (exit_price - entry_price) / entry_price
    else:
        pnl_pct = (entry_price - exit_price) / entry_price

    return {
        "entry_time": entry_ts,
        "exit_time": exit_ts,
        "direction": direction,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "pnl_pct": round(pnl_pct, 6),
    }


def _find_price_at(ts_str: str, ohlcv_df: pd.DataFrame) -> float | None:
    """Find close price at timestamp. Uses exact match or nearest."""
    if ohlcv_df.empty:
        return None
    # Convert timestamps to comparable format
    ohlcv_ts = pd.to_datetime(ohlcv_df["timestamp"])
    target = pd.to_datetime(ts_str)
    # Exact match first
    mask = ohlcv_ts == target
    if mask.any():
        return float(ohlcv_df.loc[mask.values, "close"].iloc[0])
    # Nearest match
    diffs = (ohlcv_ts - target).abs()
    idx = diffs.idxmin()
    return float(ohlcv_df.loc[idx, "close"])


def compute_statistics(trades: list[dict]) -> dict:
    """Compute trade statistics from a list of trades.

    Returns dict with: total, win_rate, total_pnl, max_drawdown,
    profit_factor, sharpe.
    """
    # Filter trades with actual PnL
    closed = [t for t in trades if t.get("pnl_pct") is not None]
    total = len(closed)

    if total == 0:
        return {
            "total": 0,
            "win_rate": 0.0,
            "total_pnl": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "sharpe": 0.0,
        }

    pnls = [t["pnl_pct"] for t in closed]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    win_rate = len(wins) / total if total > 0 else 0.0
    total_pnl = sum(pnls)

    # Max drawdown from cumulative PnL curve
    cum_pnl = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cum_pnl)
    drawdowns = running_max - cum_pnl
    max_drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Profit factor: avg_win / avg_loss (absolute)
    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = abs(np.mean(losses)) if losses else 0.0
    profit_factor = avg_win / avg_loss if avg_loss > 0 else 0.0

    # Sharpe ratio (assuming zero risk-free rate)
    pnl_arr = np.array(pnls)
    sharpe = float(pnl_arr.mean() / pnl_arr.std()) if pnl_arr.std() > 0 else 0.0

    return {
        "total": total,
        "win_rate": round(win_rate, 4),
        "total_pnl": round(total_pnl, 6),
        "max_drawdown": round(max_drawdown, 6),
        "profit_factor": round(profit_factor, 4),
        "sharpe": round(sharpe, 4),
    }


def save_backtest_result(result: dict, output_dir: Path | None = None) -> Path:
    """Save backtest result to JSON file.

    Filename: backtest_detail_YYYYMMDD_HHMMSS.json
    """
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(CST)
    filename = f"backtest_detail_{now.strftime('%Y%m%d_%H%M%S')}.json"
    path = output_dir / filename

    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    return path


def load_backtest_result(path: Path | str) -> dict:
    """Load a backtest result from JSON file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_backtest_results(output_dir: Path | None = None) -> list[Path]:
    """List all backtest result files, sorted by name (newest first)."""
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []
    files = sorted(output_dir.glob("backtest_detail_*.json"), reverse=True)
    return files
