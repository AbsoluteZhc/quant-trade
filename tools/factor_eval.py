#!/usr/bin/env python3
"""
tools/factor_eval.py — 拉取 BTC 永续合约数据，评估因子质量

用法:
  python tools/factor_eval.py                        # 默认: BTC/USDT:USDT 1h 180d
  python tools/factor_eval.py BTC/USDT:USDT 1h 90d  # 自定义
  python tools/factor_eval.py --save                 # 保存结果到 tools/output/

输出:
  每个因子的 IC / IR / IC decay / 滚动稳定性 / 多市场状态 IC
"""
import sys
import os
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

import numpy as np
import pandas as pd
from dataclasses import asdict

from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.cleaner import Cleaner
from data_hub.features.preprocessing import compute_features
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler
from factor_studio.evaluation.evaluator import FactorEvaluator
from factor_studio.evaluation.decay import compute_ic_decay
from factor_studio.evaluation.stability import rolling_ic_stability
from contracts import FactorValue


def parse_period(period: str) -> timedelta:
    unit = period[-1].lower()
    n = int(period[:-1])
    return {"h": timedelta(hours=n), "d": timedelta(days=n)}[unit]


def fetch_data(symbol: str, timeframe: str, period: str, exchange: str) -> pd.DataFrame:
    collector = MarketCollector(exchange=exchange)
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - parse_period(period)
    print(f"  拉取 {symbol} {timeframe} {period} from {exchange}...")
    rows = collector.fetch_ohlcv(symbol, timeframe, start, end)
    if not rows:
        print("  ERROR: 没有数据返回")
        sys.exit(1)
    print(f"  获取 {len(rows)} 根 K 线")

    cleaner = Cleaner({
        "dedup":   {"method": "keep_last"},
        "missing": {"method": "forward_fill", "max_fill_gap": 5},
        "outlier": {"method": "flag_not_drop", "sigma": 6},
    })
    cleaned = cleaner.clean(rows)
    df = pd.DataFrame([asdict(r) for r in cleaned])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def fetch_derivatives(symbol: str, timeframe: str, period: str, exchange: str) -> pd.DataFrame:
    """拉资金费率 + OI，合并成 DataFrame，按 timestamp 对齐。"""
    collector = MarketCollector(exchange=exchange)
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - parse_period(period)

    print(f"  拉取资金费率历史...")
    try:
        fr_rows = collector.fetch_funding_rate_history(symbol, start, end)
        print(f"  获取 {len(fr_rows)} 条资金费率")
    except Exception as e:
        print(f"  WARNING: 资金费率拉取失败 ({e})，funding_rate 将为 0")
        fr_rows = []

    print(f"  拉取 OI 历史...")
    try:
        oi_rows = collector.fetch_open_interest_history(symbol, timeframe, start, end)
        print(f"  获取 {len(oi_rows)} 条 OI")
    except Exception as e:
        print(f"  WARNING: OI 拉取失败 ({e})，open_interest 将为 0")
        oi_rows = []

    # 资金费率：每 8h 一条，需要 forward-fill 到 K 线粒度
    if fr_rows:
        fr_df = pd.DataFrame([asdict(r) for r in fr_rows])[["timestamp", "funding_rate"]]
        fr_df["timestamp"] = pd.to_datetime(fr_df["timestamp"])
        fr_df = fr_df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    else:
        fr_df = pd.DataFrame(columns=["funding_rate"])

    if oi_rows:
        oi_df = pd.DataFrame([asdict(r) for r in oi_rows])[["timestamp", "open_interest"]]
        oi_df["timestamp"] = pd.to_datetime(oi_df["timestamp"])
        oi_df = oi_df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    else:
        oi_df = pd.DataFrame(columns=["open_interest"])

    return fr_df, oi_df


def merge_derivatives(ohlcv_df: pd.DataFrame, fr_df: pd.DataFrame, oi_df: pd.DataFrame) -> pd.DataFrame:
    """把资金费率和 OI forward-fill 到 OHLCV 的时间轴上。"""
    df = ohlcv_df.copy()
    ts = df["timestamp"]

    if not fr_df.empty:
        fr_reindexed = fr_df.reindex(ts).ffill().fillna(0)
        df["funding_rate"] = fr_reindexed["funding_rate"].values
    else:
        df["funding_rate"] = 0.0

    if not oi_df.empty:
        oi_reindexed = oi_df.reindex(ts).ffill().fillna(0)
        df["open_interest"] = oi_reindexed["open_interest"].values
    else:
        df["open_interest"] = 0.0

    return df


def eval_factor(name: str, fvs: list[FactorValue], prices: pd.Series,
                fwd_rets: pd.Series, evaluator: FactorEvaluator,
                train_window: int = 200, n_periods: int = 5) -> dict:
    """计算单个因子的全套评估指标。"""
    n = len(fvs)
    result = {"name": name, "n": n}

    # --- 全样本 IC ---
    try:
        result["ic"] = round(evaluator.compute_ic(fvs, fwd_rets), 4)
        result["rank_ic"] = round(evaluator.compute_rank_ic(fvs, fwd_rets), 4)
    except Exception as e:
        result["ic"] = result["rank_ic"] = float("nan")

    # --- IR（把样本切成 n_periods 段）---
    try:
        seg = n // n_periods
        periods = []
        for i in range(n_periods):
            s, e = i * seg, (i + 1) * seg
            periods.append((fvs[s:e], fwd_rets.iloc[s:e].reset_index(drop=True)))
        result["ir"] = round(evaluator.compute_ir(periods), 4)
    except Exception as e:
        result["ir"] = float("nan")

    # --- IC decay ---
    try:
        horizons = [1, 4, 12, 24, 48]
        decay = compute_ic_decay(fvs, prices, horizons=horizons)
        result["decay"] = {h: round(v, 4) for h, v in decay.items()}
    except Exception as e:
        result["decay"] = {}

    # --- 滚动稳定性 ---
    try:
        window = min(train_window, n // 3)
        step = max(window // 5, 1)
        stats = rolling_ic_stability(fvs, fwd_rets, window=window, step=step)
        result["stability"] = {k: round(v, 4) if isinstance(v, float) else v
                                for k, v in stats.items()}
    except Exception as e:
        result["stability"] = {}

    # --- 多市场状态 IC ---
    try:
        regime = evaluator.compute_multi_regime_ic(fvs, fwd_rets, prices, regime_window=24)
        result["regime_ic"] = {k: {"ic": round(v["ic"], 4), "n": v["n"]}
                                for k, v in regime.items()}
    except Exception as e:
        result["regime_ic"] = {}

    return result


def print_report(results: list[dict], symbol: str, timeframe: str, period: str):
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  因子评估报告 — {symbol} {timeframe} {period}")
    print(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} CST")
    print(sep)

    for r in results:
        print(f"\n{'─'*70}")
        print(f"  {r['name']}  (n={r['n']})")
        print(f"{'─'*70}")

        ic = r.get("ic", float("nan"))
        ric = r.get("rank_ic", float("nan"))
        ir = r.get("ir", float("nan"))
        ic_str = f"{ic:+.4f}" if not np.isnan(ic) else "  NaN "
        ric_str = f"{ric:+.4f}" if not np.isnan(ric) else "  NaN "
        ir_str = f"{ir:+.4f}" if not np.isnan(ir) else "  NaN "

        def quality(v):
            if np.isnan(v): return ""
            a = abs(v)
            if a >= 0.05: return "★★★"
            if a >= 0.03: return "★★"
            if a >= 0.01: return "★"
            return "  (弱)"

        print(f"  IC       = {ic_str}  {quality(ic)}")
        print(f"  Rank IC  = {ric_str}  {quality(ric)}")
        print(f"  IR       = {ir_str}  {'★★★' if not np.isnan(ir) and abs(ir) >= 1.0 else '★★' if not np.isnan(ir) and abs(ir) >= 0.5 else ''}")

        if r.get("decay"):
            decay_str = "  ".join(f"h{h}={v:+.4f}" for h, v in r["decay"].items())
            print(f"  IC decay = {decay_str}")

        if r.get("stability"):
            s = r["stability"]
            ssf = s.get("same_sign_fraction", float("nan"))
            ic_std = s.get("ic_std", float("nan"))
            nw = s.get("n_windows", 0)
            ssf_str = f"{ssf:.2f}" if not np.isnan(ssf) else "NaN"
            std_str = f"{ic_std:.4f}" if not np.isnan(ic_std) else "NaN"
            stable = "稳定 ✓" if not np.isnan(ssf) and ssf >= 0.7 else "不稳定 ✗"
            print(f"  稳定性   = sign一致率={ssf_str} ({stable})  IC_std={std_str}  窗口数={nw}")

        if r.get("regime_ic"):
            parts = []
            for regime, v in r["regime_ic"].items():
                ic_v = v["ic"]
                ic_s = f"{ic_v:+.4f}" if not np.isnan(ic_v) else "NaN"
                parts.append(f"{regime}={ic_s}(n={v['n']})")
            print(f"  多状态IC = {'  '.join(parts)}")

    print(f"\n{sep}")
    print("  说明: IC>0.03 有参考价值 | IR>0.5 稳定 | sign一致率>0.7 可用")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="因子评估工具")
    parser.add_argument("symbol",    nargs="?", default="BTC/USDT:USDT")
    parser.add_argument("timeframe", nargs="?", default="1h")
    parser.add_argument("period",    nargs="?", default="180d")
    parser.add_argument("--save",    action="store_true")
    parser.add_argument("--exchange", default="binance")
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"  因子评估工具  {args.symbol} {args.timeframe} {args.period}")
    print(f"{'='*70}\n")

    # 1. 拉数据
    print("[1/4] 拉取 OHLCV 数据")
    df = fetch_data(args.symbol, args.timeframe, args.period, args.exchange)

    print("\n[2/4] 拉取衍生品数据（资金费率 + OI）")
    fr_df, oi_df = fetch_derivatives(args.symbol, args.timeframe, args.period, args.exchange)

    # 3. 合并 + 特征
    print("\n[3/4] 计算特征 + 编译因子")
    df = merge_derivatives(df, fr_df, oi_df)
    df = compute_features(df)
    n = len(df)
    print(f"  特征计算完成，共 {n} 根 K 线，{len(df.columns)} 列")

    # 前向收益（1 bar）
    prices = df["close"].reset_index(drop=True)
    fwd_rets = prices.pct_change(1).shift(-1).reset_index(drop=True)

    # 4. 编译因子
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")
    compiler = FactorCompiler()
    evaluator = FactorEvaluator()

    results = []
    for fd in factors:
        print(f"  编译 {fd.name}...")
        try:
            fn = compiler.compile(fd)
            fvs = fn(df)
            # 去掉 NaN 值（rolling warmup 期）
            valid_idx = [i for i, v in enumerate(fvs) if not np.isnan(v.value)]
            if len(valid_idx) < 50:
                print(f"    WARNING: 有效样本不足 ({len(valid_idx)})，跳过")
                continue
            fvs_valid = [fvs[i] for i in valid_idx]
            fwd_valid = fwd_rets.iloc[valid_idx].reset_index(drop=True)
            prices_valid = prices.iloc[valid_idx].reset_index(drop=True)

            r = eval_factor(fd.name, fvs_valid, prices_valid, fwd_valid, evaluator)
            results.append(r)
        except Exception as e:
            print(f"    ERROR: {e}")

    # 5. 打印报告
    print_report(results, args.symbol, args.timeframe, args.period)

    if args.save:
        import json
        out_dir = Path(__file__).parent / "output"
        out_dir.mkdir(exist_ok=True)
        safe_sym = args.symbol.replace("/", "_").replace(":", "_")
        fname = f"factor_eval_{safe_sym}_{args.timeframe}_{args.period}.json"
        out_path = out_dir / fname
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
