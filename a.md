后续每个模块的开发流程
每个模块 = 一个新对话
对。一个模块一个对话窗口。CLAUDE.md 已经准备好了，每次新对话 Claude 自动读它，能记住：

整体架构（4 层 + 接口规范）
已完成模块清单（## Completed Modules）
下一个要做的模块（## Next Module）
信号格式、数据优先级、设计原则
你不会需要重复解释任何背景。

每个模块的 Superpowers 工作流
当你开始一个新模块时：


1. 你说："实现 Phase 1.2 Data Pipeline"
   ↓
2. Claude 读 CLAUDE.md → 知道架构、进度、接口
   ↓
3. Superpowers 自动触发：
   brainstorming  → "这个模块的输入输出是什么？依赖哪些已完成模块？"
   writing-plans  → "先写 cleaner，再写 validator，最后写 store"
   executing-plans → TDD 逐文件实现
   verification    → 跑测试确认
   ↓
4. 模块完成 → Claude 更新 CLAUDE.md：
   - 已完成列表加一条
   - Next Module 指向下一个
你每次新对话只需要说一句
"实现 Phase 1.2 Data Pipeline"

Claude 读完 CLAUDE.md 就知道了全部上下文，不需要你解释任何东西。

为什么每个模块不超过一个对话
对话数	上下文占用	Claude 质量
1 个模块 / 1 对话	低	好 — 专注于一个目标
3 个模块 / 1 对话	中	开始遗忘早期讨论的细节
全 Phase 1 / 1 对话	高	后半段质量下降、出错率上升
每个模块 50-500 行代码，一次对话刚好够。

1. 快速验证（现在就能跑）


# 跑所有单元测试
make test

# 跑 E2E 全链路测试（需要网络）
make test-e2e
E2E 测试会打印类似 E2E smoke test PASSED: 176 rows → 1 signals，这是最直接的端到端验证。
检查点	验证方式

2. Phase 1 的验收标准

设计文档里 Phase 1 的目标是：

"Data flows end-to-end — CCXT market data → cleaned features → factor library → signal → backtest one strategy"
能从 Binance 拉到数据	test_fetch_ohlcv
数据清洗规则正确	test_cleaner.py 4 个测试
Parquet 存储和读取	test_store.py
特征计算正确	test_preprocessing.py
因子 YAML 加载	test_loader.py
信号生成	test_generator.py
风控门拦截弱信号	test_risk_gate.py
信号文件总线	test_signal_receiver.py
全链路	test_e2e_backtest.py

3. 目前还没覆盖的

Phase 1 的目标里有"backtest one strategy"，但 freqtrade 的回测还没接进来——SignalReceiver 策略写好了，但没有跑过 freqtrade backtesting 命令。这是 Phase 1 唯一没完全落地的部分。

如果你想完整验收，可以手动跑一次 freqtrade 回测：
freqtrade backtesting --strategy SignalReceiver --config quant/trading/config/freqtrade_config.json



继续这个 crypto 量化交易系统的开发，进入 Phase 2。

请先读 memory（MEMORY.md）和 CLAUDE.md 了解项目状态，然后用 superpowers:writing-plans 技能生成 Phase 2 的实现计划，再开始实现。

Phase 2 的目标在设计文档 docs/superpowers/specs/2026-05-12-crypto-quant-trading-system-design.md 的 Section 6 里。

注意 Phase 1 的遗留问题（memory 里有记录），特别是 freqtrade 尚未安装，需要在 Phase 2 里处理。