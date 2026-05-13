#!/usr/bin/env python3
"""
tools/gen_signals.py — 拉取 BTC 永续合约数据，跑 walk-forward，生成信号文件

用法:
  python tools/gen_signals.py                              # 默认: BTC/USDT:USDT 15m 12d
  python tools/gen_signals.py BTC/USDT:USDT 15m 30d       # 自定义
  python tools/gen_signals.py --min-strength 0.3          # 调整信号阈值
  python tools/gen_signals.py --train 500 --test 100      # 调整 walk-forward 窗口

输出:
  user_data/signals/signal.jsonl + signal.ready（供 freqtrade 回测消费）
"""
import sys
import os
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

import numpy as np
import pandas as pd

from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.cleaner import Cleaner
from data_hub.features.preprocessing import compute_features
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler
from factor_studio.backtest.walk_forward import WalkForwardBacktester


def parse_period(period: str) -> timedelta:
    unit = period[-1].lower()
    n = int(period[:-1])
    return {"h": timedelta(hours=n), "d": timedelta(days=n)}[unit]


def fetch_ohlcv(symbol, timeframe, period, exchange) -> pd.DataFrame:
    c = MarketCollector(exchange=exchange)
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - parse_period(period)
    print(f"  拉取 OHLCV {symbol} {timeframe} {period}...")
    rows = c.fetch_ohlcv(symbol, timeframe, start, end)
    print(f"  {len(rows)} 根 K 线")

    cleaner = Cleaner({"dedup": {"method": "keep_last"},
                       "missing": {"method": "forward_fill", "max_fill_gap": 5},
                       "outlier": {"method": "flag_not_drop", "sigma": 6}})
    cleaned = cleaner.clean(rows)
    df = pd.DataFrame([asdict(r) for r in cleaned])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_and_merge_derivatives(df: pd.DataFrame, symbol: str, timeframe: str,
                                 period: str, exchange: str) -> pd.DataFrame:
    """拉资金费率 + OI，forward-fill 到 OHLCV 时间轴，join 进 df。"""
    c = MarketCollector(exchange=exchange)
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - parse_period(period)

    # 资金费率（每 8h 一条，forward-fill 到 K 线粒度）
    print("  拉取资金费率历史...")
    try:
        fr_rows = c.fetch_funding_rate_history(symbol, start, end)
        print(f"  {len(fr_rows)} 条资金费率")
        fr_df = pd.DataFrame([asdict(r) for r in fr_rows])[["timestamp", "funding_rate"]]
        fr_df["timestamp"] = pd.to_datetime(fr_df["timestamp"])
        fr_df = fr_df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    except Exception as e:
        print(f"  WARNING: 资金费率失败 ({e})，填 0")
        fr_df = pd.DataFrame(columns=["funding_rate"])

    # OI（与 OHLCV 同粒度，Binance 限 500 条/次，collector 已分页）
    print("  拉取 OI 历史...")
    try:
        oi_rows = c.fetch_open_interest_history(symbol, timeframe, start, end)
        print(f"  {len(oi_rows)} 条 OI")
        oi_df = pd.DataFrame([asdict(r) for r in oi_rows])[["timestamp", "open_interest"]]
        oi_df["timestamp"] = pd.to_datetime(oi_df["timestamp"])
        oi_df = oi_df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    except Exception as e:
        print(f"  WARNING: OI 失败 ({e})，填 0")
        oi_df = pd.DataFrame(columns=["open_interest"])

    # forward-fill 到 OHLCV 时间轴
    ts_index = pd.DatetimeIndex(df["timestamp"])

    if not fr_df.empty:
        merged = fr_df.reindex(ts_index.union(fr_df.index)).sort_index().ffill()
        df["funding_rate"] = merged.reindex(ts_index)["funding_rate"].values
    else:
        df["funding_rate"] = 0.0

    if not oi_df.empty:
        merged = oi_df.reindex(ts_index.union(oi_df.index)).sort_index().ffill()
        df["open_interest"] = merged.reindex(ts_index)["open_interest"].values
    else:
        df["open_interest"] = 0.0

    df["funding_rate"] = df["funding_rate"].fillna(0.0)
    df["open_interest"] = df["open_interest"].fillna(0.0)

    fr_nonzero = (df["funding_rate"] != 0).sum()
    oi_nonzero = (df["open_interest"] != 0).sum()
    print(f"  funding_rate 非零行: {fr_nonzero}/{len(df)}")
    print(f"  open_interest 非零行: {oi_nonzero}/{len(df)}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Walk-forward 信号生成工具")
    parser.add_argument("symbol",    nargs="?", default="BTC/USDT:USDT")
    parser.add_argument("timeframe", nargs="?", default="15m")
    parser.add_argument("period",    nargs="?", default="25d",  help="回看时长（建议 ≥20d，f_funding_pressure 需要 7.5d warmup）")
    parser.add_argument("--exchange",     default="binance")
    parser.add_argument("--train",   type=int, default=400, help="训练窗口（K 线数）")
    parser.add_argument("--test",    type=int, default=100, help="测试窗口（K 线数）")
    parser.add_argument("--min-strength", type=float, default=0.2, help="最小信号强度")
    parser.add_argument("--out-dir", default="user_data/signals", help="信号输出目录")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Walk-Forward 信号生成")
    print(f"  {args.symbol} {args.timeframe} {args.period}")
    print(f"  train={args.train} test={args.test} min_strength={args.min_strength}")
    print(f"{'='*60}\n")

    # 1. OHLCV
    print("[1/4] 拉取 OHLCV")
    df = fetch_ohlcv(args.symbol, args.timeframe, args.period, args.exchange)

    # 2. 衍生品数据
    print("\n[2/4] 拉取衍生品数据")
    df = fetch_and_merge_derivatives(df, args.symbol, args.timeframe, args.period, args.exchange)

    # 3. 特征
    print("\n[3/4] 计算特征")
    df = compute_features(df)
    print(f"  {len(df)} 行，{len(df.columns)} 列")

    # 4. 加载因子 + walk-forward
    print("\n[4/4] Walk-Forward 回测")
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")

    # 检查每个因子的可用性
    compiler = FactorCompiler()
    usable = []
    for fd in factors:
        try:
            fn = compiler.compile(fd)
            # 用全量数据检测（head(50) 不够 volatility_50/zscore_720 的 warmup）
            all_vals = fn(df)
            valid = [v for v in all_vals if not np.isnan(v.value)]
            if len(valid) > 10:
                usable.append(fd)
                print(f"  ✓ {fd.name}  ({len(valid)}/{len(all_vals)} 有效值)")
            else:
                print(f"  ✗ {fd.name}  (有效值不足 {len(valid)}/{len(all_vals)}，数据可能太短)")
        except Exception as e:
            print(f"  ✗ {fd.name} ({e})")

    if not usable:
        print("  ERROR: 没有可用因子")
        sys.exit(1)

    wf = WalkForwardBacktester(
        train_window=args.train,
        test_window=args.test,
        step=args.test,  # 不重叠
        min_strength=args.min_strength,
        strategy="pump_coin_detector",
        timeframe=args.timeframe,
    )
    signals = wf.run(df, usable)
    print(f"\n  产生 {len(signals)} 个信号")

    if not signals:
        print("  没有信号（尝试降低 --min-strength）")
        sys.exit(0)

    # 统计
    buy_count = sum(1 for s in signals if s.signal in ("BUY", "OPEN_LONG"))
    sell_count = sum(1 for s in signals if s.signal in ("SELL", "CLOSE_LONG", "CLOSE"))
    print(f"  BUY/OPEN_LONG: {buy_count}  SELL/CLOSE: {sell_count}")
    print(f"  时间范围: {signals[0].timestamp} → {signals[-1].timestamp}")
    strengths = [s.strength for s in signals]
    print(f"  强度: min={min(strengths):.3f}  avg={sum(strengths)/len(strengths):.3f}  max={max(strengths):.3f}")

    # 写文件（固定路径供 freqtrade 消费）
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_file = out_dir / "signal.jsonl"
    ready_file = out_dir / "signal.ready"

    with open(sig_file, "w") as f:
        for s in signals:
            f.write(json.dumps(s.to_json(), default=str) + "\n")
    ready_file.write_text("ok")

    print(f"\n  写入: {sig_file}  ({len(signals)} 条)")
    print(f"  Ready: {ready_file}")
    print(f"\n  下一步: freqtrade backtesting --config quant/trading/config/freqtrade_config_futures.json ...")


if __name__ == "__main__":
    main()
