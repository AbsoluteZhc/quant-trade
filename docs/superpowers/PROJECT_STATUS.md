# Project Status — Crypto Quant Trading System

> 每次 session 开始前读这个文件了解当前进度和下一步任务。
> 最后更新：2026-05-15

---

## 架构（4层）

```
Layer 1: Data Hub → Layer 2: Factor Studio → Layer 2.5: Risk Gate → Layer 3: Trading Engine (freqtrade)
```

- **Data Hub:** ccxt OHLCV + derivatives history，Parquet+DuckDB，adapter pattern
- **Factor Studio:** YAML 因子库，AST-guarded 公式编译器，IC 加权信号生成，walk-forward 回测，futures 状态机，auto mining（gplearn+LightGBM）
- **Risk Gate:** 独立进程，fail-closed，YAML 可配
- **Trading Engine:** freqtrade 2026.4，file-based signal bus（JSONL + .ready flag）

**设计文档:** `docs/superpowers/specs/2026-05-12-crypto-quant-trading-system-design.md`

---

## 环境

- conda env: `freqtrade`，Python 3.11.15，freqtrade 2026.4，ccxt 4.5.53
- 运行测试：`conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/ --ignore=quant/tests/test_collector.py --ignore=quant/tests/test_market_collector.py -m 'not slow'"`
- **当前测试总数：104 passing**

---

## 已完成模块

### Phase 1 ✅（30 tests）
- `contracts.py` — 全局接口定义
- `data_hub/collectors/market.py` — MarketCollector（ccxt OHLCV + derivatives）
- `data_hub/pipeline/` — cleaner, validator, DuckDBStore
- `data_hub/features/preprocessing.py` — config-driven 特征引擎（53 种特征，26 种 kind）
- `factor_studio/library/loader.py` + `pump_coin_factors.yaml` — 因子加载器
- `factor_studio/signal/generator.py` — IC 加权信号生成
- `factor_studio/evaluation/evaluator.py` — IC/IR/decay/stability/regime
- `risk_gate/gate.py` — Layer 2.5，fail-closed
- `trading/strategies/signal_receiver.py` — freqtrade strategy + JSONL signal bus
- `adapters/alpha_klines.py` — BN Alpha thin adapter
- `Makefile` + E2E backtest test

### Phase 2 Core ✅（57 tests）
- derivatives history pipeline（fetch_funding_rate_history, fetch_open_interest_history）
- YAML-driven features（`config/features/default.yaml`，66 列特征）
- FactorCompiler（AST-guarded，whitelist: zscore/oi_change/oi_std/rank/abs/clip/log）
- Evaluator IR/decay/stability/multi-regime
- Walk-forward backtester（`factor_studio/backtest/walk_forward.py`）
- freqtrade integration（spot + futures config）

### Phase 2 Extensions ✅

**Factor Warehouse（2026-05-14）**
- `master_factors.yaml` — 53 模板 × param_grid → 80+ 因子，7 类别
- 12 种新 feature kind（kmid/klen/kup/klow/ema/macd/bollinger/wr/bias/adx 等）
- FactorLoader 支持 param_grid 展开（`{placeholder}` 替换 + itertools.product）
- `quant/tests/test_master_factors.py` — 8 tests

**Paper Trading ✅**
- `tools/paper_trader.py` — 每 15 分钟 tick：fetch → features → walk-forward → risk gate → signal.jsonl（覆盖模式）
- `tools/paper_report.py` — 读 freqtrade dry_run SQLite，打印胜率/PnL/最近交易（CST）
- `quant/config/paper_trading.yaml` — 所有参数
- 运行：Terminal 1 `python tools/paper_trader.py`，Terminal 2 `make paper-trade`，报告 `make paper-report`

**Futures Signal State Machine ✅**
- `SignalGenerator` 改为有状态，FLAT/LONG/SHORT 三态，双阈值（entry=0.2, exit=0.1）
- 跨 window 持续：WalkForwardBacktester 在 futures 模式下复用同一个 generator
- 信号语义：OPEN_LONG / CLOSE_LONG / OPEN_SHORT / CLOSE_SHORT
- Design: `docs/superpowers/specs/2026-05-14-futures-signal-state-machine-design.md`

**Backtest Detail Dashboard ✅**
- `tools/dashboard.py` — Streamlit 主应用（5 tab，全部完整实现）
- `tools/dashboard_backtest.py` — run/save/load/pair_signals_to_trades/compute_statistics/build_figure
- `tools/dashboard_data.py` — 数据加载层（cached/live eval，signal log，proxy fallback）
- 运行：`conda run -n freqtrade bash -c "PYTHONPATH=quant streamlit run tools/dashboard.py"`
- 代理 fallback：proxy_cfg 不通时自动直连

**Dashboard 4 Tabs ✅（2026-05-15）**
- Tab 1 因子排名：IC/Rank IC/IR/stability/regime IC 彩色表格（绿/黄/红阈值），含因子公式列
- Tab 2 IC 热力图：牛/震荡/熊三市场状态 × 因子 heatmap（RdYlGn，midpoint=0）
- Tab 3 IC 衰减：horizon=[1,4,12,24,48] 折线图，含 IC=0/0.03 参考线
- Tab 4 信号日志：最近信号表格，CST 时间，因子贡献展开，BUY/SELL 统计
- 支持缓存结果（factor_eval_*.json）和实时计算两种模式，实时计算自动保存结果

**Auto Mining ✅（2026-05-15）**
- `quant/factor_studio/mining/lgbm_ranker.py` — LightGBM 特征重要性排序
- `quant/factor_studio/mining/gplearn_miner.py` — SymbolicTransformer + AST 公式翻译（已修复 X1/X10 替换顺序 bug）
- `quant/factor_studio/mining/candidate_filter.py` — IC 阈值 + 复杂度 + 跨 symbol 稳定性过滤
- `tools/mine_factors.py` — CLI 入口，完整 pipeline
- 默认参��：`--timeframe 1h --days 60 --max-complexity 30`，parsimony=0.005
- 运行：`python tools/mine_factors.py --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT --forward-bars 8 --generations 40 --population 2000 --n-programs 50`
- 13 tests passing

**因子库扩充（2026-05-15）**
- `pump_coin_factors.yaml`：16 → 21 个因子（新增 5 个 mined 因子）
- 新增：f_vol_corr_divergence, f_momentum_vol_scaled, f_vol_momentum_interaction, f_reversal_strength, f_atr_bb_corr
- 跨 symbol IC（BTC/ETH/SOL）均 > 0.10，1h 数据验证

---

## 各模块使用方式

### 环境准备

```bash
# 激活 conda 环境
conda activate freqtrade

# 运行测试（104 tests）
conda run -n freqtrade bash -c "PYTHONPATH=quant pytest quant/tests/ --ignore=quant/tests/test_collector.py --ignore=quant/tests/test_market_collector.py -m 'not slow'"
```

### 1. 因子评估（factor_eval）

评估因子库中所有因子的 IC/IR/decay/stability/regime 表现。

```bash
# 评估并保存结果到 tools/output/
conda run -n freqtrade bash -c "PYTHONPATH=quant python tools/factor_eval.py --symbol BTC/USDT:USDT --timeframe 1h --period 60d --save"

# 评估多个 symbol
conda run -n freqtrade bash -c "PYTHONPATH=quant python tools/factor_eval.py --symbol ETH/USDT:USDT --timeframe 1h --period 60d --save"
```

输出：`tools/output/factor_eval_*.json`（供 dashboard 使用）

### 2. 因子挖掘（mine_factors）

用 LightGBM + gplearn 自动发现新因子公式。

```bash
# 标准挖掘（推荐参数）
conda run -n freqtrade bash -c "PYTHONPATH=quant python tools/mine_factors.py \
  --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
  --timeframe 1h --days 60 \
  --forward-bars 8 --generations 40 --population 2000 --n-programs 50"
```

输出：`tools/output/candidate_factors_*.yaml`（候选因子草稿，人工审核后加入因子库）

入库标准：跨 BTC/ETH/SOL 三个 symbol，|IC| > 0.05 有效，> 0.10 显著

### 3. Dashboard（Streamlit 可视化）

```bash
# 启动 dashboard
conda run -n freqtrade bash -c "PYTHONPATH=quant streamlit run tools/dashboard.py"
```

5 个 Tab：
- **因子排名**：IC/IR/stability 彩色表格（需先有 factor_eval 缓存或使用实时计算）
- **IC 热力图**：牛/震荡/熊三市场状态 heatmap
- **IC 衰减**：horizon=[1,4,12,24,48] 折线图
- **信号日志**：最近信号表格（CST 时间）
- **回测详情**：在线拉取数据 → walk-forward 回测 → K线+信号图 + 统计

### 4. Walk-Forward 信号生成

```bash
# 生成信号文件（供 freqtrade 消费）
conda run -n freqtrade bash -c "PYTHONPATH=quant python tools/gen_signals.py \
  --symbol BTC/USDT:USDT --timeframe 1h --period 60d --mode futures"
```

输出：`user_data/signals/signal.jsonl` + `signal.ready`

### 5. Paper Trading（模拟交易）

```bash
# Terminal 1: 信号生成循环（每 15 分钟一次）
conda run -n freqtrade bash -c "PYTHONPATH=quant python tools/paper_trader.py"

# 或单次运行
make paper-signals

# Terminal 2: freqtrade dry-run 消费信号
make paper-trade

# 查看报告
make paper-report
```

配置：`quant/config/paper_trading.yaml`

### 6. Freqtrade 回测

```bash
# Spot 回测
make backtest

# Futures 回测
conda run -n freqtrade freqtrade backtesting \
  --config quant/trading/config/freqtrade_config_futures.json \
  --strategy SignalReceiver \
  --timerange 20260401-20260515
```

### 7. K线 & 特征可视化

```bash
# K线图
conda run -n freqtrade bash -c "PYTHONPATH=quant python tools/klines.py --symbol BTC/USDT:USDT --timeframe 1h --period 2h"

# 特征计算展示
conda run -n freqtrade bash -c "PYTHONPATH=quant python tools/features.py"
```

---

## 工具脚本速查（tools/）

| 脚本 | 功能 |
|------|------|
| `factor_eval.py` | 因子评估（IC/IR/decay/stability/regime），--save 保存 JSON |
| `mine_factors.py` | Auto mining CLI（LightGBM → gplearn → filter → YAML 草稿） |
| `dashboard.py` | Streamlit 主应用（5 tab，全部实现） |
| `dashboard_data.py` | Dashboard 数据加载层（cached/live/signals） |
| `dashboard_backtest.py` | 回测逻辑（run/save/load/stats/chart） |
| `gen_signals.py` | walk-forward 信号生成 |
| `paper_trader.py` | 模拟交易信号生成循环 |
| `paper_report.py` | 每日 PnL 报告 |
| `klines.py` | K线可视化 |
| `features.py` | 特征计算展示 |

---

## 关键设计决策

1. IC 权重：`abs(IC)` 为权重大小，`sign(IC)` 单独翻转因子方向
2. Walk-forward step = test_window（不重叠）
3. 信号文件：覆盖模式 signal.jsonl + signal.ready flag
4. freqtrade：spot config（can_short=False）+ futures config（can_short=True，BTC/USDT:USDT）
5. 人机反馈：飞书 webhook，不用 Telegram
6. Futures 状态机：双阈值（entry=0.2, exit=0.1），FLAT/LONG/SHORT 三态，跨 window 持续
7. Mining 默认 timeframe：1h（信噪比优于 15m），parsimony=0.005（控制公式复杂度）

---

## 待做规划（优先级顺序）

### 1. 策略调优知识体系（待定）
- 目标：让 AI 具备量化调优能力（挖掘因子 → 更新因子库 → 分析 IC → 选因子子集 → 网格搜索参数 → 对比结果 → 给出建议）
- 候选方案：CLAUDE.md 新增"策略调优知识库"章节 + `strategy-tuning` skill（执行层）
- **待用户决策后再实现**

### 2. P1/P2 数据源（低优先级）
- stablecoin mint/burn、TVL、listing announcements（DeFiLlama、CryptoPanic）
- Twitter mentions、vesting unlock

---

## 原则

- Auto Mining 已完成 → 因子库已有 21 个验证因子 → Dashboard 全部 5 tab 已完整实现
- 新因子入库标准：跨 BTC/ETH/SOL 三个 symbol，|IC| > 0.05 有效，> 0.10 显著
- 所有时间显示用 CST（UTC+8），存储层保持 UTC
