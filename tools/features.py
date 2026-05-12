#!/usr/bin/env python3
"""
tools/features.py — 拉取 K 线并计算特征，打印或保存 CSV

用法:
  python tools/features.py                            # 默认: BTC/USDT 1h 最近30d
  python tools/features.py LAB/USDT:USDT 1h 7d       # 永续合约 1h 最近7d
  python tools/features.py BTC/USDT 1h 30d --save    # 保存 CSV 到 tools/output/
  python tools/features.py BTC/USDT 1h 30d --tail 10 # 只显示最近10行

参数:
  symbol       交易对
  timeframe    K线周期: 1m 5m 15m 1h 4h 1d
  period       回看时长: 1h 2h 24h 7d 30d
  --save       保存 CSV（默认只打印）
  --tail N     只显示最近 N 行（默认20）
  --exchange   交易所，默认 binance
  --cols       指定显示的列，逗号分隔（默认显示核心特征）
"""
import sys
import os
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.cleaner import Cleaner
from data_hub.features.preprocessing import compute_features
import pandas as pd

DEFAULT_COLS = [
    "close", "volume",
    "returns_1", "returns_5", "returns_20",
    "sma_20", "volatility_20",
    "volume_ratio", "price_position_20", "zscore_returns_20",
]


def parse_period(period: str) -> timedelta:
    unit = period[-1].lower()
    n = int(period[:-1])
    return {"h": timedelta(hours=n), "d": timedelta(days=n), "m": timedelta(minutes=n)}[unit]


def fetch_and_compute(symbol: str, timeframe: str, period: str, exchange: str) -> pd.DataFrame:
    collector = MarketCollector(exchange=exchange)
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - parse_period(period)

    rows = collector.fetch_ohlcv(symbol, timeframe, start, end)
    if not rows:
        print(f"No data returned for {symbol} {timeframe}")
        sys.exit(1)

    cleaner = Cleaner({
        "dedup":   {"method": "keep_last"},
        "missing": {"method": "forward_fill", "max_fill_gap": 5},
        "outlier": {"method": "flag_not_drop", "sigma": 6},
    })
    cleaned = cleaner.clean(rows)

    df = pd.DataFrame([r.__dict__ for r in cleaned])
    df["timestamp"] = pd.to_datetime(df["timestamp"]) + pd.Timedelta(hours=8)  # UTC→CST
    df = df.set_index("timestamp")

    return compute_features(df)


def main():
    parser = argparse.ArgumentParser(description="特征计算工具")
    parser.add_argument("symbol",    nargs="?", default="BTC/USDT", help="交易对")
    parser.add_argument("timeframe", nargs="?", default="1h",       help="K线周期")
    parser.add_argument("period",    nargs="?", default="30d",      help="回看时长")
    parser.add_argument("--save",    action="store_true",           help="保存 CSV")
    parser.add_argument("--tail",    type=int, default=20,          help="显示最近N行")
    parser.add_argument("--exchange", default="binance",            help="交易所")
    parser.add_argument("--cols",    default="",                    help="指定列，逗号分隔")
    args = parser.parse_args()

    print(f"Fetching {args.symbol} {args.timeframe} last {args.period} from {args.exchange}...")
    df = fetch_and_compute(args.symbol, args.timeframe, args.period, args.exchange)
    print(f"Got {len(df)} candles, computed {len(df.columns)} columns")

    cols = [c.strip() for c in args.cols.split(",")] if args.cols else DEFAULT_COLS
    cols = [c for c in cols if c in df.columns]

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 160)

    print(f"\nLatest {args.tail} rows [{', '.join(cols)}]:")
    print(df[cols].tail(args.tail).to_string())

    # NaN 统计
    print("\nNaN summary (warmup期正常):")
    for c in cols:
        n_nan = df[c].isna().sum()
        if n_nan > 0:
            print(f"  {c:<25} NaN={n_nan}/{len(df)}")

    if args.save:
        out_dir = Path(__file__).parent / "output"
        out_dir.mkdir(exist_ok=True)
        safe_sym = args.symbol.replace("/", "_").replace(":", "_")
        fname = f"{args.exchange}_{safe_sym}_{args.timeframe}_{args.period}_features.csv"
        out_path = out_dir / fname
        df.to_csv(str(out_path))
        print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
