# Backtest Detail Dashboard — Design Spec

## Overview

Add a "回测详情" tab to the existing Factor Manager Dashboard (`tools/dashboard.py`) that shows:
- Candlestick chart with entry/exit markers
- Per-bar factor values as synchronized subplots
- Trade detail table (strength, position, factor contributions, PnL)
- Backtest summary statistics

Users can trigger a new backtest from the UI or load a previously saved result.

## Environment

All dependencies install into the `freqtrade` conda env (Python 3.11, streamlit, plotly, etc.).

## Architecture

This feature is a new tab added to the existing Dashboard. It is implemented **after** the base Dashboard plan (2026-05-13-phase2-dashboard.md) is complete. Extends `tools/dashboard.py` and `tools/dashboard_data.py` with a new "回测详情" tab. One new helper file `tools/dashboard_backtest.py` encapsulates the backtest-specific logic (run, save, load, trade pairing, stats) to keep `dashboard.py` manageable.

### Data Flow

```
User clicks "运行回测" (or loads saved result)
  → fetch_data (DuckDB store OR MarketCollector, user-selectable)
  → compute_features (existing preprocessing)
  → WalkForwardBacktester.run(df, factors) → list[Signal]
  → compute factor time-series for display
  → save result to tools/output/backtest_detail_*.json
  → render: K-line + markers + factor subplots + trade table + stats
```

### Result Persistence

Each backtest run saves a JSON file:
```
tools/output/backtest_detail_YYYYMMDD_HHMMSS.json
```

Schema:
```json
{
  "metadata": {
    "symbol": "BTC/USDT:USDT",
    "timeframe": "15m",
    "strategy": "pump_coin_detector",
    "period": "30d",
    "created_at": "2026-05-14T10:30:00+08:00",
    "data_source": "online"
  },
  "ohlcv": [
    {"timestamp": "...", "open": 0, "high": 0, "low": 0, "close": 0, "volume": 0}
  ],
  "signals": [
    {
      "timestamp": "...", "signal": "BUY", "strength": 0.72,
      "position": 1.0, "factors": {"f_funding_pressure": -0.3, "f_oi_surge": 1.2}
    }
  ],
  "factor_series": {
    "f_funding_pressure": [0.1, 0.2, ...],
    "f_oi_surge": [0.5, 0.3, ...]
  },
  "trades": [
    {
      "entry_time": "...", "exit_time": "...", "direction": "LONG",
      "entry_strength": 0.72, "exit_strength": 0.0,
      "position": 1.0, "pnl_pct": 0.023,
      "stake_amount": null
    }
  ]
}
```

The `trades` array pairs entry/exit signals into complete round-trip trades. `stake_amount` is null unless freqtrade backtest data is available (from `tradesv3.dryrun.sqlite`).

## UI Layout

### Sidebar (回测详情 tab active)

```
策略:        [pump_coin_detector ▾]
交易对:      [BTC/USDT:USDT      ]
时间范围:    [30d ▾]
数据来源:    ○ 本地缓存  ○ 在线拉取
────────────────────────────
显示因子:
  ☑ f_funding_pressure
  ☑ f_oi_surge
  ☐ f_momentum_20
  ☐ f_volume_climax
  ☐ f_volatility_regime
────────────────────────────
加载历史:   [backtest_detail_20260514_103000 ▾]
────────────────────────────
[▶ 运行回测]
```

- **策略下拉**: scans `quant/factor_studio/library/*.yaml` for available strategies
- **显示因子 multiselect**: populated from the selected strategy's factor list. Default: first 3 factors checked.
- **加载历史**: lists `tools/output/backtest_detail_*.json` files, newest first
- **运行回测**: triggers walk-forward, saves result, renders

### Main Area

```
┌─────────────────────────────────────────────────────┐
│ [1] K 线图 + 开平仓标记                (height: 40%) │
│     Plotly Candlestick                               │
│     ▲ green triangle = BUY/OPEN_LONG                 │
│     ▼ red triangle = SELL/CLOSE_LONG/OPEN_SHORT      │
│     hover: time, direction, strength, position,      │
│            factor values, stake_amount (if avail)     │
├─────────────────────────────────────────────────────┤
│ [2] 因子子图 (每个勾选的因子一行)       (height: 15% each) ��
│     Line chart, shared x-axis with K-line            │
│     Signal bars highlighted (vertical span)          │
│     Zero line dashed                                 │
├─────────────────────────────────────────────────────┤
│ [3] 成交量柱状图                        (height: 15%) │
│     Bar chart, colored by close > open               │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ [4] 回测统计摘要                                      │
│     col1: 总交易数  col2: 胜率  col3: 总PnL          │
│     col4: 最大回撤  col5: 盈亏比  col6: Sharpe       │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ [5] 交易明细表                                        │
│     时间(CST) | 方向 | 强度 | 仓位 | 金额 |          │
│     因子贡献(展开) | PnL% | 持仓时长                   │
└─────────────────────────────────────────────────────┘
```

### Plotly Implementation

Use `plotly.subplots.make_subplots` with `shared_xaxes=True`:
- Row 1: Candlestick + signal markers (scatter, mode='markers')
- Row 2..N: Factor line charts (one per selected factor)
- Row N+1: Volume bar chart

Height ratios: K-line gets `row_heights=[0.4]`, each factor gets `0.15`, volume gets `0.15`. Remaining space distributed proportionally.

Signal markers:
- BUY/OPEN_LONG: green triangle-up, placed at candle low - offset
- SELL/CLOSE_LONG/OPEN_SHORT/CLOSE_SHORT: red triangle-down, placed at candle high + offset

Hover template for markers:
```
%{customdata[0]}<br>
方向: %{customdata[1]}<br>
强度: %{customdata[2]:.3f}<br>
仓位: %{customdata[3]:.1%}<br>
金额: %{customdata[4]}<br>
---因子---<br>
f_funding_pressure: %{customdata[5]:+.3f}<br>
f_oi_surge: %{customdata[6]:+.3f}<br>
```

### Factor Subplot Behavior

- Each checked factor renders as a line chart in its own subplot row
- Unchecking a factor removes its subplot row entirely (re-renders the figure)
- Signal timestamps are highlighted with vertical semi-transparent rectangles (`add_vrect`)
- Zero line shown as dashed gray

### Trade Pairing Logic

Signals are paired into round-trip trades:
1. BUY/OPEN_LONG opens a trade
2. SELL/CLOSE_LONG/CLOSE closes it
3. If no explicit close before next open, the previous trade is closed at the new open's timestamp
4. Unpaired trailing opens are marked as "open" in the table

PnL calculation:
- `pnl_pct = (exit_price - entry_price) / entry_price` for LONG
- `pnl_pct = (entry_price - exit_price) / entry_price` for SHORT

### Statistics

| Metric | Formula |
|--------|---------|
| 总交易数 | count of paired trades |
| 胜率 | trades with pnl > 0 / total |
| 总PnL | sum of pnl_pct |
| 最大回撤 | max peak-to-trough of cumulative PnL curve |
| 盈亏比 | avg_win / abs(avg_loss) |
| Sharpe | mean(pnl) / std(pnl) * sqrt(trades_per_day * 365) |

### freqtrade Integration (Optional Enrichment)

If `user_data/tradesv3.dryrun.sqlite` exists, attempt to match signals to freqtrade trades by timestamp + symbol. When matched:
- `stake_amount` is populated from freqtrade's trade record
- Actual PnL (in USDT) is shown alongside percentage PnL
- This is best-effort — unmatched signals show "—" for amount fields

## Scope Boundaries

**In scope:**
- New "回测详情" tab in existing Dashboard
- Walk-forward backtest trigger from UI
- Load/save backtest results (JSON)
- Plotly candlestick + factor subplots + volume
- Signal markers with full hover info
- Trade table + statistics
- Factor visibility toggle (multiselect)
- Data source toggle (local/online)

**Out of scope:**
- Multi-symbol simultaneous backtest (one symbol at a time)
- Parameter optimization UI (that's a separate feature)
- Live streaming / auto-refresh
- Comparison of two backtest runs side-by-side (future enhancement)
- Feishu notifications from Dashboard

## Dependencies

All in `freqtrade` conda env:
- streamlit (already installed)
- plotly (already in dashboard plan)
- pandas, numpy (already installed)
- Existing quant/ modules: WalkForwardBacktester, FactorLoader, FactorCompiler, compute_features, MarketCollector, DuckDBStore

No new pip packages required.
