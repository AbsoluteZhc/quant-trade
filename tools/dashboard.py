"""tools/dashboard.py — Factor Manager Dashboard

Run: conda run -n freqtrade streamlit run tools/dashboard.py
"""
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Factor Manager",
    page_icon="\U0001f4ca",
    layout="wide",
)

st.sidebar.title("Factor Manager")
st.sidebar.markdown("---")

# Tab layout
tab_rank, tab_heatmap, tab_decay, tab_signals, tab_backtest = st.tabs(
    ["因子排名", "IC 热力图", "IC 衰减", "信号日志", "回测详情"]
)

# Placeholder tabs (to be implemented by base dashboard plan)
with tab_rank:
    st.info("因子排名 — 待实现（base dashboard plan）")

with tab_heatmap:
    st.info("IC 热力图 — 待实现（base dashboard plan）")

with tab_decay:
    st.info("IC 衰减 — 待实现（base dashboard plan）")

with tab_signals:
    st.info("信号日志 — 待实现（base dashboard plan）")

# -- Tab 5: Backtest Detail -----------------------------------------------
with tab_backtest:
    st.subheader("回测详情")

    from dashboard_backtest import (
        run_backtest, save_backtest_result, load_backtest_result,
        list_backtest_results, build_backtest_figure, compute_statistics,
    )
    from factor_studio.library.loader import FactorLoader
    import glob as _glob

    # -- Sidebar controls --
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 回测设置")

    # Strategy selection
    strategy_files = _glob.glob(
        os.path.join(os.path.dirname(__file__), '..', 'quant', 'factor_studio', 'library', '*.yaml')
    )
    strategy_names = [Path(f).stem for f in strategy_files if not Path(f).stem.startswith("_")]
    if not strategy_names:
        strategy_names = ["pump_coin_factors"]
    bt_strategy = st.sidebar.selectbox("策略", strategy_names, key="bt_strategy")

    bt_symbol = st.sidebar.text_input("交易对", value="BTC/USDT:USDT", key="bt_symbol")
    bt_timeframe = st.sidebar.selectbox("周期", ["15m", "1h", "4h"], key="bt_timeframe")
    bt_period = st.sidebar.selectbox("时间范围", ["7d", "14d", "30d", "60d", "90d"],
                                      index=2, key="bt_period")
    bt_source = st.sidebar.radio("数据来源", ["在线拉取", "本地缓存"], key="bt_source")

    # Factor visibility
    try:
        loader = FactorLoader()
        all_factors = loader.load(bt_strategy)
        factor_names = [f.name for f in all_factors]
    except Exception:
        factor_names = []

    default_selected = factor_names[:3] if len(factor_names) >= 3 else factor_names
    bt_selected_factors = st.sidebar.multiselect(
        "显示因子", factor_names, default=default_selected, key="bt_factors"
    )

    # Load history
    bt_history_files = list_backtest_results()
    bt_load_history = None
    if bt_history_files:
        file_labels = ["(不加载)"] + [f.name for f in bt_history_files]
        bt_load_label = st.sidebar.selectbox("加载历史", file_labels, key="bt_history")
        if bt_load_label != "(不加载)":
            bt_load_history = bt_history_files[file_labels.index(bt_load_label) - 1]

    bt_run = st.sidebar.button("▶ 运行回测", type="primary", key="bt_run")

    # -- Main rendering --
    bt_result = None

    # Load proxy from dev.yaml
    try:
        import yaml
        dev_cfg_path = os.path.join(os.path.dirname(__file__), '..', 'quant', 'config', 'dev.yaml')
        with open(dev_cfg_path) as f:
            dev_cfg = yaml.safe_load(f) or {}
        proxy_cfg = dev_cfg.get("proxies", {})
    except Exception:
        proxy_cfg = {}

    if bt_run:
        with st.spinner(f"正在回测 {bt_symbol} {bt_timeframe} {bt_period}..."):
            from data_hub.collectors.market import MarketCollector
            from data_hub.features.preprocessing import compute_features
            from data_hub.pipeline.cleaner import Cleaner

            period_days = int(bt_period.rstrip("d"))
            end = datetime.utcnow()
            start = end - timedelta(days=period_days)

            # Try with proxy first, fallback to direct connection
            rows = None
            if proxy_cfg:
                try:
                    collector = MarketCollector(exchange="binance", proxies=proxy_cfg)
                    rows = collector.fetch_ohlcv(bt_symbol, bt_timeframe, start, end)
                except Exception:
                    pass
            if not rows:
                collector = MarketCollector(exchange="binance")
                rows = collector.fetch_ohlcv(bt_symbol, bt_timeframe, start, end)
            if not rows:
                st.error("无法获取数据")
            else:
                cleaner = Cleaner({"dedup": {"method": "keep_last"},
                                   "missing": {"method": "forward_fill", "max_fill_gap": 5},
                                   "outlier": {"method": "flag_not_drop", "sigma": 6}})
                cleaned = cleaner.clean(rows)
                df = pd.DataFrame([asdict(r) for r in cleaned])
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = df.sort_values("timestamp").reset_index(drop=True)

                # Derivatives
                try:
                    fr_rows = collector.fetch_funding_rate_history(bt_symbol, start, end)
                    fr_df = pd.DataFrame([asdict(r) for r in fr_rows])[["timestamp", "funding_rate"]]
                    fr_df["timestamp"] = pd.to_datetime(fr_df["timestamp"])
                    fr_df = fr_df.set_index("timestamp").sort_index()
                    ts_idx = pd.DatetimeIndex(df["timestamp"])
                    df["funding_rate"] = (fr_df.reindex(ts_idx.union(fr_df.index))
                                          .sort_index().ffill().reindex(ts_idx)["funding_rate"]
                                          .fillna(0).values)
                except Exception:
                    df["funding_rate"] = 0.0

                try:
                    oi_rows = collector.fetch_open_interest_history(bt_symbol, bt_timeframe, start, end)
                    oi_df = pd.DataFrame([asdict(r) for r in oi_rows])[["timestamp", "open_interest"]]
                    oi_df["timestamp"] = pd.to_datetime(oi_df["timestamp"])
                    oi_df = oi_df.set_index("timestamp").sort_index()
                    ts_idx = pd.DatetimeIndex(df["timestamp"])
                    df["open_interest"] = (oi_df.reindex(ts_idx.union(oi_df.index))
                                           .sort_index().ffill().reindex(ts_idx)["open_interest"]
                                           .fillna(0).values)
                except Exception:
                    df["open_interest"] = 0.0

                df = compute_features(df)

                bt_result = run_backtest(
                    df=df, strategy=bt_strategy, symbol=bt_symbol,
                    timeframe=bt_timeframe, period=bt_period,
                    data_source="online" if bt_source == "在线拉取" else "local",
                )
                path = save_backtest_result(bt_result)
                st.success(f"回测完成，已保存到 {path.name}")

    elif bt_load_history is not None:
        bt_result = load_backtest_result(bt_load_history)
        st.caption(f"已加载: {bt_load_history.name}")

    # Render result
    if bt_result is not None:
        # Chart
        fig = build_backtest_figure(
            bt_result["ohlcv"],
            bt_result["signals"],
            bt_result["factor_series"],
            selected_factors=bt_selected_factors,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Statistics
        stats = compute_statistics(bt_result["trades"])
        st.markdown("---")
        st.subheader("回测统计")
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("总交易数", stats["total"])
        col2.metric("胜率", f"{stats['win_rate']:.1%}")
        col3.metric("总PnL", f"{stats['total_pnl']:+.4%}")
        col4.metric("最大回撤", f"{stats['max_drawdown']:.4%}")
        col5.metric("盈亏比", f"{stats['profit_factor']:.2f}")
        col6.metric("Sharpe", f"{stats['sharpe']:.2f}")

        # Trade table
        st.markdown("---")
        st.subheader("交易明细")
        if bt_result["trades"]:
            trades_df = pd.DataFrame(bt_result["trades"])
            trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"])
            if trades_df["exit_time"].notna().any():
                trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"])
                trades_df["持仓时长"] = (trades_df["exit_time"] - trades_df["entry_time"]).astype(str)
            else:
                trades_df["持仓时长"] = "—"

            col_map = {
                "entry_time": "开仓时间", "exit_time": "平仓时间",
                "direction": "方向", "entry_price": "开仓价", "exit_price": "平仓价",
                "pnl_pct": "PnL%",
            }
            # Only rename columns that exist
            col_map = {k: v for k, v in col_map.items() if k in trades_df.columns}
            display_trades = trades_df.rename(columns=col_map)
            if "PnL%" in display_trades.columns:
                display_trades["PnL%"] = display_trades["PnL%"].apply(
                    lambda x: f"{x:+.4%}" if x is not None and not pd.isna(x) else "持仓中"
                )
            st.dataframe(display_trades, use_container_width=True, height=300)
        else:
            st.info("无交易记录")
    else:
        st.info("点击左侧「▶ 运行回测」或选择历史结果查看。")
