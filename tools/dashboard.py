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

import glob as _glob
import json as _json
import yaml
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from dashboard_data import (
    list_cached_results, load_cached,
    results_to_summary_df, results_to_decay_df,
    run_live_eval, load_latest_signals,
)

st.set_page_config(
    page_title="Factor Manager",
    page_icon="\U0001f4ca",
    layout="wide",
)

st.sidebar.title("Factor Manager")
st.sidebar.markdown("---")

# Load proxy config early — used by both factor eval and backtest
try:
    dev_cfg_path = os.path.join(os.path.dirname(__file__), '..', 'quant', 'config', 'dev.yaml')
    with open(dev_cfg_path) as f:
        dev_cfg = yaml.safe_load(f) or {}
    proxy_cfg = dev_cfg.get("proxies", {})
except Exception:
    proxy_cfg = {}

st.sidebar.markdown("### 因子评估")
# Strategy selection for factor eval
strategy_files2 = _glob.glob(
    os.path.join(os.path.dirname(__file__), '..', 'quant', 'factor_studio', 'library', '*.yaml')
)
fe_strategy_names = [Path(f).stem for f in strategy_files2 if not Path(f).stem.startswith("_")]
if not fe_strategy_names:
    fe_strategy_names = ["pump_coin_factors"]
fe_strategy = st.sidebar.selectbox("因子库", fe_strategy_names, key="fe_strategy")

fe_data_source = st.sidebar.radio("数据来源", ["缓存结果", "实时计算"], key="fe_data_source")

fe_cached_files = list_cached_results()
fe_selected_file = None
fe_run = False
if fe_data_source == "缓存结果":
    if fe_cached_files:
        fe_file_labels = [f.name for f in fe_cached_files]
        fe_selected_label = st.sidebar.selectbox("选择缓存文件", fe_file_labels, key="fe_cache_file")
        fe_selected_file = fe_cached_files[fe_file_labels.index(fe_selected_label)]
    else:
        st.sidebar.warning("无缓存文件。先运行: python tools/factor_eval.py --save")
else:
    fe_symbol = st.sidebar.text_input("交易对", value="BTC/USDT:USDT", key="fe_symbol")
    fe_timeframe = st.sidebar.selectbox("周期", ["15m", "1h", "4h"], index=1, key="fe_timeframe")
    fe_period = st.sidebar.selectbox("回看时长", ["30d", "60d", "90d"], index=1, key="fe_period")
    fe_run = st.sidebar.button("▶ 运行因子评估", type="primary", key="fe_run")

# Load factor eval data
fe_results = []
if fe_data_source == "缓存结果" and fe_selected_file:
    fe_results = load_cached(fe_selected_file)
elif fe_data_source == "实时计算" and fe_run:
    with st.spinner(f"正在评估 {fe_symbol} {fe_timeframe} {fe_period}..."):
        fe_results = run_live_eval(
            symbol=fe_symbol, timeframe=fe_timeframe, period=fe_period,
            strategy=fe_strategy, proxies=proxy_cfg or None,
        )
    if fe_results:
        out_dir = Path(os.path.dirname(__file__)) / "output"
        out_dir.mkdir(exist_ok=True)
        safe_sym = fe_symbol.replace("/", "_").replace(":", "_")
        fname = f"factor_eval_{safe_sym}_{fe_timeframe}_{fe_period}.json"
        with open(out_dir / fname, "w") as f:
            _json.dump(fe_results, f, indent=2, default=str)
        st.sidebar.success(f"已保存 output/{fname}")

fe_summary_df = results_to_summary_df(fe_results) if fe_results else None
fe_decay_df = results_to_decay_df(fe_results) if fe_results else None

# Tab layout
tab_rank, tab_heatmap, tab_decay, tab_signals, tab_backtest = st.tabs(
    ["因子排名", "IC 热力图", "IC 衰减", "信号日志", "回测详情"]
)

# Placeholder tabs (to be implemented by base dashboard plan)
with tab_rank:
    st.subheader("因子综合排名")
    if fe_summary_df is None or fe_summary_df.empty:
        st.info("左侧选择缓存文件或运行实时评估。")
    else:
        display_df = fe_summary_df.copy()
        display_df = display_df.rename(columns={
            "factor": "因子", "formula": "公式", "n": "样本数",
            "ic": "IC", "rank_ic": "Rank IC", "ir": "IR",
            "sign_consistency": "符号一致率", "ic_std": "IC波动",
            "ic_bull": "IC(牛)", "ic_ranging": "IC(震荡)", "ic_bear": "IC(熊)",
        })

        def _color_ic(val):
            if pd.isna(val): return ""
            if abs(val) >= 0.05: return "background-color: #d4edda"
            if abs(val) >= 0.03: return "background-color: #fff3cd"
            return "background-color: #f8d7da"

        def _color_consistency(val):
            if pd.isna(val): return ""
            if val >= 0.7: return "background-color: #d4edda"
            if val >= 0.5: return "background-color: #fff3cd"
            return "background-color: #f8d7da"

        ic_cols = [c for c in ["IC", "Rank IC", "IC(牛)", "IC(震荡)", "IC(熊)"] if c in display_df.columns]
        consistency_cols = ["符号一致率"] if "符号一致率" in display_df.columns else []
        styled = display_df.style \
            .map(_color_ic, subset=ic_cols) \
            .map(_color_consistency, subset=consistency_cols) \
            .format({
                "IC": "{:+.4f}", "Rank IC": "{:+.4f}", "IR": "{:+.4f}",
                "符号一致率": "{:.2f}", "IC波动": "{:.4f}",
                "IC(牛)": "{:+.4f}", "IC(震荡)": "{:+.4f}", "IC(熊)": "{:+.4f}",
            }, na_rep="—")
        st.dataframe(styled, use_container_width=True, height=400)
        st.caption("绿=|IC|≥0.05  黄=|IC|≥0.03  红=|IC|<0.03 | 符号一致率≥0.7为稳定因子")

with tab_heatmap:
    st.subheader("多市场状态 IC 热力图")
    if fe_summary_df is None or fe_summary_df.empty:
        st.info("左侧选择缓存文件或运行实时评估。")
    else:
        regime_cols = [c for c in ["ic_bull", "ic_ranging", "ic_bear"] if c in fe_summary_df.columns]
        if not regime_cols:
            st.warning("无市场状态 IC 数据。")
        else:
            heatmap_data = fe_summary_df.set_index("factor")[regime_cols].T
            heatmap_data.index = ["牛市", "震荡", "熊市"][:len(regime_cols)]
            fig = px.imshow(
                heatmap_data.astype(float),
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
                aspect="auto",
                text_auto=".3f",
                labels={"x": "因子", "y": "市场状态", "color": "IC"},
                title="各因子在不同市场状态下的 IC",
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("颜色越绿 IC 越高，越红越低。理想因子在三种状态下 IC 同号。")

with tab_decay:
    st.subheader("IC 衰减曲线")
    if fe_decay_df is None or fe_decay_df.empty:
        st.info("左侧选择缓存文件或运行实时评估。")
    else:
        fig = px.line(
            fe_decay_df,
            x="horizon", y="ic",
            color="factor",
            markers=True,
            labels={"horizon": "预测 Horizon（K 线数）", "ic": "IC", "factor": "因子"},
            title="IC 随预测 Horizon 的衰减",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.add_hline(y=0.03, line_dash="dot", line_color="green",
                      annotation_text="IC=0.03 参考线")
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("曲线越平缓，因子在更长持仓周期仍有效。快速衰减到 0 的因子只适合短线。")

with tab_signals:
    st.subheader("最近信号日志")
    sig_df = load_latest_signals()

    if sig_df.empty:
        st.info("暂无信号。先运行: python tools/gen_signals.py")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("信号总数", len(sig_df))
        buy_n = sig_df["signal"].isin(["BUY", "OPEN_LONG"]).sum()
        sell_n = sig_df["signal"].isin(["SELL", "CLOSE_LONG", "CLOSE", "OPEN_SHORT"]).sum()
        col2.metric("BUY/OPEN_LONG", int(buy_n))
        col3.metric("SELL/SHORT", int(sell_n))

        display_cols = [c for c in ["timestamp_cst", "symbol", "signal", "strength", "strategy"] if c in sig_df.columns]
        if "factors" in sig_df.columns:
            factors_expanded = sig_df["factors"].apply(
                lambda x: x if isinstance(x, dict) else {}
            ).apply(pd.Series)
            sig_display = pd.concat([sig_df[display_cols], factors_expanded], axis=1)
        else:
            sig_display = sig_df[display_cols].copy()

        rename_map = {
            "timestamp_cst": "时间(CST)", "symbol": "交易对",
            "signal": "方向", "strength": "强度", "strategy": "策略",
        }
        sig_display = sig_display.rename(columns={k: v for k, v in rename_map.items() if k in sig_display.columns})
        if "强度" in sig_display.columns:
            sig_display["强度"] = sig_display["强度"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")

        st.dataframe(sig_display, use_container_width=True, height=400)
        st.caption("时间已转换为 CST (UTC+8)  |  来源: user_data/signals/")

# -- Tab 5: Backtest Detail -----------------------------------------------
with tab_backtest:
    st.subheader("回测详情")

    from dashboard_backtest import (
        run_backtest, save_backtest_result, load_backtest_result,
        list_backtest_results, build_backtest_figure, compute_statistics,
    )
    from factor_studio.library.loader import FactorLoader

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
