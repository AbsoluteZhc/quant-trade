---
name: project-quant-system
description: "Crypto quant trading system — architecture, phase plan, and current progress"
metadata:
  node_type: memory
  type: project
  originSessionId: b21d8798-2d77-4444-8c4d-644a616dca34
---

Hybrid 4-layer crypto quant trading system. Phase 1 + Phase 2 Core complete. Phase 2 Extensions 大部分已实现。

**Why:** Personal use + research. Medium-low frequency, multi-coin (BTC/ETH/SOL), spot + perps.

**Architecture:**
- Layer 1: Data Hub (ccxt OHLCV + derivatives history, Parquet+DuckDB, adapter pattern)
- Layer 2: Factor Studio (YAML factor library, AST-guarded formula compiler, IC-weighted signal gen, full evaluator, **futures 状态机**)
- Layer 2.5: Risk Gate (independent process, fail-closed)
- Layer 3: Trading Engine (freqtrade 2026.4, file-based signal bus JSONL+.ready flag)

**Design doc:** `docs/superpowers/specs/2026-05-12-crypto-quant-trading-system-design.md`
**Phase 1 plan:** `docs/superpowers/plans/2026-05-12-phase-1-foundation.md`
**Phase 2 Core plan:** `docs/superpowers/plans/2026-05-13-phase-2-core.md`

**Phase 1 状态: 完成（30 tests passing）**
**Phase 2 Core 状态: 完成（57 tests passing，futures backtest verified）**
**当前测试总数: 86 passing**

**Phase 2 Core 关键决策：**
1. IC 权重：abs(IC) 为权重大小，sign(IC) 单独翻转因子方向
2. Walk-forward step = test_window（不重叠），YAML step_bars 可改
3. 信号文件：覆盖模式 signal.jsonl + signal.ready flag
4. freqtrade：spot config (freqtrade_config.json, can_short=False) + futures config (freqtrade_config_futures.json, can_short=True, use_order_book=true, BTC/USDT:USDT)
5. Signal 语义：BUY/SELL/CLOSE（现货别名）+ OPEN_LONG/CLOSE_LONG/OPEN_SHORT/CLOSE_SHORT（合约）
6. 人机反馈：飞书 webhook，不用 Telegram
7. Futures 状态机：双阈值（entry=0.2, exit=0.1），FLAT/LONG/SHORT 三态，跨 window 持续

**freqtrade 环境：**
- conda env: freqtrade，Python 3.11.15，freqtrade 2026.4，ccxt 4.5.53
- 安装文档：docs/superpowers/setup/freqtrade-install.md
- 运行测试：conda run -n freqtrade bash -c "PYTHONPATH=quant pytest ..."

**工具脚本（tools/）：**
- tools/klines.py — K线可视化
- tools/features.py — 特征计算展示
- tools/factor_eval.py — 因子评估（IC/IR/decay/stability/regime），--save 保存 JSON
- tools/gen_signals.py — walk-forward 信号生成，写 user_data/signals/signal.jsonl
- tools/dashboard.py — Streamlit 主应用（5 tab，回测详情完整实现，其余 4 tab placeholder）
- tools/dashboard_backtest.py — 回测逻辑（run, save/load, trade pairing, stats, chart builder）
- tools/paper_trader.py ✅ — 信号生成循环（fetch → features → walk-forward → risk gate → signal.jsonl）
- tools/paper_report.py ✅ — 每日 PnL 报告（读 freqtrade dry_run SQLite）

**Phase 2 Extensions 状态：**
- Dashboard 计划：docs/superpowers/plans/2026-05-13-phase2-dashboard.md ✅ 已写好（637行，5个task）— 4 个 placeholder tab 待实现
- Paper Trading：✅ **已实现**（4 个 task 全部完成，3 个测试通过）
  - `tools/paper_trader.py` — 每 15 分钟一个 tick：fetch → features → walk-forward → risk gate → 写 signal.jsonl（覆盖模式）
  - `tools/paper_report.py` — 读 freqtrade dry_run SQLite，打印胜率/PnL/最近交易（CST 时间）
  - `quant/config/paper_trading.yaml` — 所有参数（symbol/timeframe/mode/windows/threshold）
  - 运行方式：Terminal 1 `python tools/paper_trader.py`，Terminal 2 `make paper-trade`，报告 `make paper-report`
  - 单次测试：`make paper-signals`（--once 模式）
  - 配置 `mode: futures`，信号输出 OPEN_LONG/CLOSE_LONG/OPEN_SHORT/CLOSE_SHORT
- Futures Signal State Machine：✅ **已实现**（3 个 task，10 个新测试通过）
  - Design: `docs/superpowers/specs/2026-05-14-futures-signal-state-machine-design.md`
  - Plan: `docs/superpowers/plans/2026-05-14-futures-signal-state-machine.md`
- Auto Mining 计划：docs/superpowers/plans/2026-05-13-phase2-auto-mining.md ✅ 已写好（1003行，6个task）— **下一个要实现**
- Backtest Detail Dashboard：✅ **已实现**（5个task全部完成，16个测试通过）

**待做规划（优先级顺序）：**

1. **Auto Mining**（下一个 session）
   - 执行 `docs/superpowers/plans/2026-05-13-phase2-auto-mining.md`（6 个 task）
   - gplearn SymbolicTransformer 生成候选公式 → LightGBM 特征重要性排序 → IC/IR/stability 过滤 → 人工审核入库
   - 人机反馈：系统挖掘候选，人决定是否加入 YAML library

2. **因子筛选 + 入库**（Auto Mining 完成后）
   - 用 Auto Mining 产出的候选因子跑 IC/IR 评估
   - 人工审核，选择有效因子加入 pump_coin_factors.yaml
   - 当前因子库 16 个，未经充分验证

3. **Dashboard 4 个 placeholder tab**（因子库稳定后）
   - 执行 `docs/superpowers/plans/2026-05-13-phase2-dashboard.md`（5 个 task，已写好）
   - 因子排名、IC 热力图、IC 衰减、信号日志
   - 先做 Auto Mining 再做 dashboard，否则展示的是未验证的空数据
   - 计划已完整，随时可执行

**原则：** Auto Mining → 因子验证入库 → Dashboard 可视化。顺序不能反。

4. **策略调优知识体系**（待定，用户还在考虑方案）
   - 目标：让 AI 具备量化调优能力，能完成：挖掘因子 → 更新因子库 → 分析 IC → 选因子子集 → 网格搜索参数 → 对比结果 → 给出建议
   - 候选方案：CLAUDE.md 新增"策略调优知识库"章节（因子分类/IC 标准/参数经验值/决策树）+ 一个 `strategy-tuning` skill（执行层）
   - 也可以只做 CLAUDE.md 章节，不做 skill
   - **待用户决策后再实现**
