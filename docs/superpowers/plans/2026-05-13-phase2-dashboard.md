# Factor Manager Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit dashboard that shows factor heatmap, IC/IR rankings, decay curves, and walk-forward signal history — replacing terminal-only output from `tools/factor_eval.py`.

**Architecture:** Single-file Streamlit app at `tools/dashboard.py`. Reads data from two sources: (1) live computation via existing `quant/` modules (FactorLoader, FactorCompiler, FactorEvaluator, etc.), (2) cached JSON results saved by `tools/factor_eval.py --save`. No new backend — the dashboard is a thin visualization layer over existing evaluation code. Streamlit runs in base env (already has streamlit 1.51.0).

**Tech Stack:** streamlit 1.51.0 (base env), pandas, numpy, plotly (for interactive charts), existing `quant/` modules.

---

## Scope

**In scope:**
- Factor heatmap: IC per factor per time window (rolling)
- Factor ranking table: IC, Rank IC, IR, stability, regime IC side-by-side
- IC decay chart: line chart per factor across horizons [1, 4, 12, 24, 48]
- Walk-forward signal log: table of recent signals with factor contributions
- Sidebar controls: symbol, timeframe, period, refresh

**Out of scope:**
- Real-time auto-refresh (use Streamlit's manual refresh button)
- Factor weight editing UI (that's the Feishu HIL bot's job)
- Authentication / multi-user

---

## File Structure

```
tools/
├── dashboard.py              # Create: Task 1-5 — main Streamlit app
├── dashboard_data.py         # Create: Task 1 — data loading + caching layer
├── factor_eval.py            # Existing — --save flag already writes JSON to tools/output/
└── output/
    └── *.json                # Existing — cached eval results
```

---

### Task 1: Data loading layer (`dashboard_data.py`)

**Files:**
- Create: `tools/dashboard_data.py`
- Test: manual — `python tools/dashboard_data.py` prints a summary

The dashboard needs data in two modes:
1. **Cached**: load the latest JSON from `tools/output/factor_eval_*.json` (fast, no network)
2. **Live**: call `factor_eval.py`'s logic directly (slow, needs network)

This task builds the cached path only. Live path is Task 4.

- [ ] **Step 1: Create `tools/dashboard_data.py`**

```python
"""tools/dashboard_data.py — data loading layer for the dashboard.

Two modes:
  cached: load latest JSON from tools/output/factor_eval_*.json
  live:   run evaluation inline (imported by dashboard.py)
"""
import sys
import os
import json
import glob
from pathlib import Path
from datetime import datetime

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


if __name__ == "__main__":
    files = list_cached_results()
    if not files:
        print("No cached results found. Run: python tools/factor_eval.py --save")
        sys.exit(0)
    print(f"Found {len(files)} cached result(s). Latest: {files[0].name}")
    results = load_cached(files[0])
    df = results_to_summary_df(results)
    print(df.to_string(index=False))
```

- [ ] **Step 2: Verify it runs**

Run: `python tools/dashboard_data.py`

If no cached file exists yet, run first: `python tools/factor_eval.py --save`
Expected output: table with factor names, IC, IR, sign_consistency columns.

---

### Task 2: Dashboard skeleton + sidebar (`dashboard.py`)

**Files:**
- Create: `tools/dashboard.py`

- [ ] **Step 1: Create `tools/dashboard.py` skeleton**

```python
"""tools/dashboard.py — Factor Manager Dashboard

Run: streamlit run tools/dashboard.py
"""
import sys
import os
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard_data import (
    list_cached_results, load_cached,
    results_to_summary_df, results_to_decay_df,
)

st.set_page_config(
    page_title="Factor Manager",
    page_icon="📊",
    layout="wide",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("Factor Manager")
st.sidebar.markdown("---")

data_source = st.sidebar.radio("数据来源", ["缓存结果", "实时计算"])

cached_files = list_cached_results()
selected_file = None
if cached_files:
    file_labels = [f.name for f in cached_files]
    selected_label = st.sidebar.selectbox("选择缓存文件", file_labels)
    selected_file = cached_files[file_labels.index(selected_label)]
else:
    st.sidebar.warning("没有缓存文件。先运行: python tools/factor_eval.py --save")

if data_source == "实时计算":
    symbol = st.sidebar.text_input("交易对", value="BTC/USDT:USDT")
    timeframe = st.sidebar.selectbox("周期", ["15m", "1h", "4h"])
    period = st.sidebar.selectbox("回看时长", ["30d", "60d", "90d", "180d"])
    run_live = st.sidebar.button("运行评估", type="primary")
else:
    run_live = False

st.sidebar.markdown("---")
st.sidebar.caption(f"更新时间: {datetime.now().strftime('%H:%M:%S')}")

# ── Main area placeholder ─────────────────────────────────────────────────────
st.title("📊 Factor Manager Dashboard")

if selected_file is None and not run_live:
    st.info("左侧选择缓存文件，或切换到实时计算模式。")
    st.stop()

# Load data
if data_source == "缓存结果" and selected_file:
    results = load_cached(selected_file)
    st.caption(f"数据来源: {selected_file.name}")
else:
    results = []  # filled in Task 4

if not results:
    st.warning("暂无数据。")
    st.stop()

summary_df = results_to_summary_df(results)
decay_df = results_to_decay_df(results)

st.success(f"已加载 {len(results)} 个因子的评估结果")
st.dataframe(summary_df, use_container_width=True)
```

- [ ] **Step 2: Verify it launches**

Run: `streamlit run tools/dashboard.py`
Expected: browser opens, sidebar shows, table renders if cached file exists. No errors in terminal.

---

### Task 3: Factor ranking table + IC heatmap

**Files:**
- Modify: `tools/dashboard.py` — replace the `st.dataframe` placeholder with styled tables and heatmap

- [ ] **Step 1: Replace the bottom of `dashboard.py` (after `st.success(...)`) with:**

```python
import plotly.express as px
import plotly.graph_objects as go

# ── Tab layout ────────────────────────────────────────────────────────────────
tab_rank, tab_heatmap, tab_decay, tab_signals = st.tabs(
    ["因子排名", "IC 热力图", "IC 衰减", "信号日志"]
)

# ── Tab 1: Factor ranking ─────────────────────────────────────────────────────
with tab_rank:
    st.subheader("因子综合排名")

    display_df = summary_df.copy()
    display_df = display_df.rename(columns={
        "factor": "因子", "n": "样本数",
        "ic": "IC", "rank_ic": "Rank IC", "ir": "IR",
        "sign_consistency": "符号一致率", "ic_std": "IC波动",
        "ic_bull": "IC(牛)", "ic_ranging": "IC(震荡)", "ic_bear": "IC(熊)",
    })

    def color_ic(val):
        if pd.isna(val): return ""
        if abs(val) >= 0.05: return "background-color: #d4edda"
        if abs(val) >= 0.03: return "background-color: #fff3cd"
        return "background-color: #f8d7da"

    def color_consistency(val):
        if pd.isna(val): return ""
        if val >= 0.7: return "background-color: #d4edda"
        if val >= 0.5: return "background-color: #fff3cd"
        return "background-color: #f8d7da"

    styled = display_df.style \
        .applymap(color_ic, subset=["IC", "Rank IC", "IC(牛)", "IC(震荡)", "IC(熊)"]) \
        .applymap(color_consistency, subset=["符号一致率"]) \
        .format({
            "IC": "{:+.4f}", "Rank IC": "{:+.4f}", "IR": "{:+.4f}",
            "符号一致率": "{:.2f}", "IC波动": "{:.4f}",
            "IC(牛)": "{:+.4f}", "IC(震荡)": "{:+.4f}", "IC(熊)": "{:+.4f}",
        }, na_rep="—")

    st.dataframe(styled, use_container_width=True, height=300)

    st.caption("绿=|IC|≥0.05  黄=|IC|≥0.03  红=|IC|<0.03 | 符号一致率≥0.7为稳定因子")

# ── Tab 2: IC heatmap ─────────────────────────────────────────────────────────
with tab_heatmap:
    st.subheader("多市场状态 IC 热力图")

    regime_cols = ["ic_bull", "ic_ranging", "ic_bear"]
    heatmap_data = summary_df.set_index("factor")[regime_cols].T
    heatmap_data.index = ["牛市", "震荡", "熊市"]

    fig = px.imshow(
        heatmap_data.astype(float),
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        aspect="auto",
        text_auto=".3f",
        labels={"x": "因子", "y": "市场状态", "color": "IC"},
        title="各因子在不同市场状态下的 IC",
    )
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("颜色越绿 IC 越高，越红越低。理想因子在三种状态下 IC 同号。")
```

- [ ] **Step 2: Install plotly if needed**

Run: `pip show plotly 2>&1 | grep Version || pip install plotly`
Expected: plotly version printed or installed.

- [ ] **Step 3: Verify tabs render**

Run: `streamlit run tools/dashboard.py`
Expected: "因子排名" tab shows colored table, "IC 热力图" tab shows heatmap. No errors.

---

### Task 4: IC decay chart + live computation

**Files:**
- Modify: `tools/dashboard.py` — add decay tab content + live computation path
- Modify: `tools/dashboard_data.py` — add `run_live_eval()` function

- [ ] **Step 1: Add `run_live_eval` to `dashboard_data.py`**

Append to `tools/dashboard_data.py`:
```python
def run_live_eval(symbol: str, timeframe: str, period: str,
                   exchange: str = "binance") -> list[dict]:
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
        return {"h": timedelta(hours=n), "d": timedelta(days=n)}[unit]

    collector = MarketCollector(exchange=exchange)
    end = datetime.utcnow()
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
    factors = loader.load("pump_coin_factors")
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

            r = {"name": fd.name, "n": len(fvs_v)}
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
        except Exception:
            continue

    return results
```

- [ ] **Step 2: Wire live computation into `dashboard.py`**

In `dashboard.py`, replace the `results = []  # filled in Task 4` line with:
```python
else:
    if run_live:
        with st.spinner(f"正在计算 {symbol} {timeframe} {period}..."):
            from dashboard_data import run_live_eval
            results = run_live_eval(symbol, timeframe, period)
        if results:
            # Auto-save
            import json
            from pathlib import Path
            out_dir = Path(__file__).parent / "output"
            out_dir.mkdir(exist_ok=True)
            safe_sym = symbol.replace("/", "_").replace(":", "_")
            fname = f"factor_eval_{safe_sym}_{timeframe}_{period}.json"
            with open(out_dir / fname, "w") as f:
                json.dump(results, f, indent=2, default=str)
            st.success(f"评估完成，已保存到 output/{fname}")
    else:
        results = []
```

- [ ] **Step 3: Add IC decay chart to Tab 3 in `dashboard.py`**

In the `with tab_decay:` block (add after the heatmap tab block):
```python
with tab_decay:
    st.subheader("IC 衰减曲线")
    if decay_df.empty:
        st.info("暂无衰减数据。")
    else:
        fig = px.line(
            decay_df,
            x="horizon", y="ic",
            color="factor",
            markers=True,
            labels={"horizon": "预测 Horizon（K 线数）", "ic": "IC", "factor": "因子"},
            title="IC 随预测 Horizon 的衰减",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.add_hline(y=0.03, line_dash="dot", line_color="green",
                      annotation_text="IC=0.03 参考线")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("曲线越平缓，因子在更长持仓周期仍有效。快速衰减到 0 的因子只适合短线。")
```

- [ ] **Step 4: Verify decay chart and live mode**

Run: `streamlit run tools/dashboard.py`
Expected:
- "IC 衰减" tab shows line chart with one line per factor
- Switching to "实时计算" mode and clicking "运行评估" triggers spinner, then shows results

---

### Task 5: Signal log tab + final polish

**Files:**
- Modify: `tools/dashboard.py` — add signal log tab
- Modify: `tools/dashboard_data.py` — add `load_latest_signals()`

- [ ] **Step 1: Add `load_latest_signals` to `dashboard_data.py`**

Append to `tools/dashboard_data.py`:
```python
def load_latest_signals(signals_dir: Path = None) -> pd.DataFrame:
    """Load the most recent signal.jsonl from user_data/signals/."""
    if signals_dir is None:
        signals_dir = Path(__file__).parent.parent / "user_data" / "signals"

    jsonl_files = sorted(signals_dir.glob("signals_*.jsonl"), reverse=True)
    # Also check legacy signal.jsonl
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
    # Convert UTC → CST (+8)
    df["timestamp_cst"] = df["timestamp"].dt.tz_convert("Asia/Shanghai")
    return df.sort_values("timestamp", ascending=False).reset_index(drop=True)
```

- [ ] **Step 2: Add signal log to Tab 4 in `dashboard.py`**

In the `with tab_signals:` block:
```python
with tab_signals:
    st.subheader("最近信号日志")
    from dashboard_data import load_latest_signals
    sig_df = load_latest_signals()

    if sig_df.empty:
        st.info("暂无信号。先运行: python tools/gen_signals.py")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("信号总数", len(sig_df))
        buy_n = (sig_df["signal"].isin(["BUY", "OPEN_LONG"])).sum()
        sell_n = (sig_df["signal"].isin(["SELL", "CLOSE_LONG", "CLOSE", "OPEN_SHORT"])).sum()
        col2.metric("BUY/OPEN_LONG", buy_n)
        col3.metric("SELL/SHORT", sell_n)

        display_cols = ["timestamp_cst", "symbol", "signal", "strength", "strategy"]
        factor_cols = []
        if "factors" in sig_df.columns:
            # Expand factors dict into columns
            factors_expanded = sig_df["factors"].apply(
                lambda x: x if isinstance(x, dict) else {}
            ).apply(pd.Series)
            factor_cols = list(factors_expanded.columns)
            sig_display = pd.concat([sig_df[display_cols], factors_expanded], axis=1)
        else:
            sig_display = sig_df[display_cols]

        sig_display = sig_display.rename(columns={
            "timestamp_cst": "时间(CST)", "symbol": "交易对",
            "signal": "方向", "strength": "强度", "strategy": "策略",
        })
        sig_display["强度"] = sig_display["强度"].map("{:.3f}".format)

        st.dataframe(sig_display, use_container_width=True, height=400)
        st.caption(f"来源文件: user_data/signals/  |  时间已转换为 CST (UTC+8)")
```

- [ ] **Step 3: Final verification — run full dashboard**

Run: `streamlit run tools/dashboard.py`

Verify all 4 tabs work:
1. "因子排名" — colored table with IC/IR/stability
2. "IC 热力图" — regime heatmap
3. "IC 衰减" — decay line chart
4. "信号日志" — signal table with CST timestamps

No Python errors in terminal. All tabs render without exceptions.

- [ ] **Step 4: Commit**

```bash
git add tools/dashboard.py tools/dashboard_data.py
git commit -m "feat(dashboard): Streamlit factor manager — ranking, heatmap, decay, signal log"
```

---

## Self-Review

**Spec coverage:**
- Factor heatmap ✓ (Tab 2 — regime IC heatmap)
- Factor ranking table ✓ (Tab 1)
- IC decay chart ✓ (Tab 3)
- Walk-forward signal log ✓ (Tab 4)
- Sidebar controls ✓ (symbol, timeframe, period, data source)
- Live computation ✓ (Task 4)
- CST timestamps ✓ (load_latest_signals converts UTC→CST)

**Placeholder scan:** None found.

**Type consistency:**
- `results_to_summary_df` returns `pd.DataFrame` — used in Task 2, 3 ✓
- `results_to_decay_df` returns `pd.DataFrame` — used in Task 3 ✓
- `load_latest_signals` returns `pd.DataFrame` — used in Task 5 ✓
- `run_live_eval` returns `list[dict]` — same shape as `load_cached` ✓
