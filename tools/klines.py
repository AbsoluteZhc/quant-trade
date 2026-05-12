#!/usr/bin/env python3
"""
tools/klines.py — 拉取 K 线并可视化

用法:
  python tools/klines.py                          # 默认: BTC/USDT 1h 最近24h
  python tools/klines.py LAB/USDT:USDT 1m 2h     # 永续合约 1m 最近2h
  python tools/klines.py ETH/USDT 15m 7d          # 现货 15m 最近7d
  python tools/klines.py BTC/USDT 1h 30d --save   # 保存图片到 tools/output/

参数:
  symbol       交易对，如 BTC/USDT 或 LAB/USDT:USDT（永续合约加 :USDT）
  timeframe    K线周期: 1m 5m 15m 1h 4h 1d
  period       回看时长: 1h 2h 24h 7d 30d
  --save       保存图片（默认只显示）
  --exchange   交易所，默认 binance
  --max-candles 最多显示多少根，默认 120
"""
import sys
import os
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

from data_hub.collectors.market import MarketCollector
import ccxt
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt


def parse_period(period: str) -> timedelta:
    unit = period[-1].lower()
    n = int(period[:-1])
    return {"h": timedelta(hours=n), "d": timedelta(days=n), "m": timedelta(minutes=n)}[unit]


def is_perp(symbol: str) -> bool:
    return ":" in symbol


CST = timezone(timedelta(hours=8))  # UTC+8 北京时间


def fetch_klines(symbol: str, timeframe: str, period: str, exchange: str) -> pd.DataFrame:
    collector = MarketCollector(exchange=exchange)
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - parse_period(period)
    rows = collector.fetch_ohlcv(symbol, timeframe, start, end)
    if not rows:
        print(f"No data returned for {symbol} {timeframe}")
        sys.exit(1)
    df = pd.DataFrame([r.__dict__ for r in rows])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # 统一转为北京时间（CST UTC+8）显示
    df["timestamp"] = df["timestamp"] + pd.Timedelta(hours=8)
    df = df.set_index("timestamp")[["open", "high", "low", "close", "volume"]]
    return df


def fetch_perp_info(symbol: str, exchange: str) -> dict:
    """Fetch mark price, index price, funding rate for perpetual contracts."""
    api = getattr(ccxt, exchange)({"enableRateLimit": True})
    result = {"mark_price": None, "index_price": None, "funding_rate": None, "next_funding": None}
    try:
        fr = api.fetch_funding_rate(symbol)
        result["funding_rate"] = fr.get("fundingRate")
        result["next_funding"] = fr.get("nextFundingDatetime")
        result["mark_price"]   = fr.get("markPrice")
        result["index_price"]  = fr.get("indexPrice")
    except Exception as e:
        print(f"Warning: fetch_funding_rate failed: {e}")

    # Fallback: fetch mark price separately if not returned above
    if result["mark_price"] is None:
        try:
            mp = api.fetch_mark_price(symbol)
            result["mark_price"] = mp.get("markPrice")
        except Exception:
            pass

    # Fallback: fetch index price separately (OKX uses base symbol without :USDT)
    if result["index_price"] is None:
        try:
            base = symbol.split(":")[0]   # e.g. LAB/USDT
            inst_id = base.replace("/", "-")  # LAB-USDT
            r = api.publicGetMarketIndexTickers({"instId": inst_id})
            if r.get("data"):
                result["index_price"] = float(r["data"][0]["idxPx"])
        except Exception:
            pass

    return result


def plot(df: pd.DataFrame, symbol: str, timeframe: str, period: str,
         exchange: str, max_candles: int, save: bool, perp_info: dict):
    df = df.tail(max_candles)

    latest_close = df["close"].iloc[-1]
    period_high   = df["high"].max()
    period_low    = df["low"].min()

    mc = mpf.make_marketcolors(
        up="#26a69a", down="#ef5350",
        edge="inherit", wick="inherit", volume="inherit"
    )
    style = mpf.make_mpf_style(
        marketcolors=mc, base_mpf_style="nightclouds",
        gridstyle="--", gridcolor="#333"
    )

    # Horizontal lines: latest close, period high/low, mark/index price
    hlines_vals   = [latest_close, period_high, period_low]
    hlines_colors = ["#ffffff",   "#26a69a",   "#ef5350"]
    hlines_styles = ["--",        "-.",         "-."]
    hlines_widths = [1.2,          0.8,          0.8]

    title = f"{exchange.upper()}  {symbol}  {timeframe}  last {period}  ({len(df)} candles)  [CST UTC+8]"

    fig, axes = mpf.plot(
        df,
        type="candle",
        style=style,
        title=title,
        ylabel="Price (USDT)",
        volume=True,
        figsize=(16, 9),
        warn_too_much_data=max_candles + 1,
        hlines=dict(
            hlines=hlines_vals,
            colors=hlines_colors,
            linestyle=hlines_styles,
            linewidths=hlines_widths,
        ),
        returnfig=True,
    )

    ax = axes[0]

    # Annotate latest close
    ax.annotate(
        f"Last: {latest_close:.6g}",
        xy=(1.001, latest_close), xycoords=("axes fraction", "data"),
        color="#ffffff", fontsize=9, va="center",
    )
    # Period high / low
    ax.annotate(
        f"H: {period_high:.6g}",
        xy=(1.001, period_high), xycoords=("axes fraction", "data"),
        color="#26a69a", fontsize=9, va="center",
    )
    ax.annotate(
        f"L: {period_low:.6g}",
        xy=(1.001, period_low), xycoords=("axes fraction", "data"),
        color="#ef5350", fontsize=9, va="center",
    )
    # Left-top info box (perp only): funding rate + mark/index price
    if perp_info:
        fr = perp_info.get("funding_rate")
        fr_color = "#ef5350" if (fr or 0) > 0 else "#26a69a"
        info_lines = []
        if fr is not None:
            info_lines.append(f"Funding Rate: {fr*100:+.4f}%")
        if perp_info.get("next_funding"):
            info_lines.append(f"Next Funding: {perp_info['next_funding'][:16]}")
        if perp_info.get("mark_price"):
            info_lines.append(f"Mark Price:  {perp_info['mark_price']:.6g}")
        if perp_info.get("index_price"):
            info_lines.append(f"Index Price: {perp_info['index_price']:.6g}")
        if info_lines:
            ax.text(
                0.01, 0.97, "\n".join(info_lines),
                transform=ax.transAxes,
                color=fr_color, fontsize=10,
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1a2e", alpha=0.8, edgecolor=fr_color),
            )

    fig.tight_layout()

    if save:
        out_dir = Path(__file__).parent / "output"
        out_dir.mkdir(exist_ok=True)
        safe_sym = symbol.replace("/", "_").replace(":", "_")
        fname = f"{exchange}_{safe_sym}_{timeframe}_{period}.png"
        out_path = out_dir / fname
        fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="K线可视化工具")
    parser.add_argument("symbol",     nargs="?", default="BTC/USDT",  help="交易对")
    parser.add_argument("timeframe",  nargs="?", default="1h",        help="K线周期")
    parser.add_argument("period",     nargs="?", default="24h",       help="回看时长")
    parser.add_argument("--save",     action="store_true",            help="保存图片")
    parser.add_argument("--exchange", default="binance",              help="交易所")
    parser.add_argument("--max-candles", type=int, default=120,       help="最多显示根数")
    args = parser.parse_args()

    print(f"Fetching {args.symbol} {args.timeframe} last {args.period} from {args.exchange}...")
    df = fetch_klines(args.symbol, args.timeframe, args.period, args.exchange)
    print(f"Got {len(df)} candles  |  latest close: {df['close'].iloc[-1]:.6g}")

    perp_info = {}
    if is_perp(args.symbol):
        print("Fetching perp info (mark/index/funding)...")
        perp_info = fetch_perp_info(args.symbol, args.exchange)
        if perp_info.get("funding_rate") is not None:
            print(f"  Funding rate: {perp_info['funding_rate']*100:+.4f}%  "
                  f"Mark: {perp_info.get('mark_price')}  "
                  f"Index: {perp_info.get('index_price')}")

    plot(df, args.symbol, args.timeframe, args.period,
         args.exchange, args.max_candles, args.save, perp_info)


if __name__ == "__main__":
    main()
