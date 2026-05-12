# Crypto Quantitative Trading System Design

**Date:** 2026-05-12
**Status:** Approved (v2 — post-review)
**Scope:** Personal tool + research platform for medium-low frequency crypto trading

---

## 1. Overview

A hybrid architecture for crypto quantitative trading that combines:

- **Factor Studio** — independent factor research, mining, evaluation, and signal generation
- **Data Hub** — multi-source data ingestion (CEX, on-chain, sentiment, valuation) with unified schema
- **Risk Gate** — independent risk firewall between signals and execution
- **Trading Engine** — freqtrade for strategy execution and backtesting

### Design Goals

- Personal use: run strategies and execute trades
- Research: factor discovery, backtesting, strategy iteration
- Multi-source data: CEX (ccxt), on-chain, community/news sentiment, valuation data
- Multi-coin: BTC and altcoins, spot and perpetual contracts
- Flexible strategy design: easily add/change factors, swap strategies, adapt new data sources
- Each layer independently developable, testable, and deployable
- **Human-in-the-loop:** system suggests, human decides. No autonomous parameter changes.

---

## 2. High-Level Architecture

Four layers with one-way dependencies:

```
Layer 1: Data Hub (data ingestion & governance)
    ↓ standardized data
Layer 2: Factor Studio (factor research & signal generation)
    ↓ trading signals (JSON)
Layer 2.5: Risk Gate (independent risk firewall)
    ↓ passed signals
Layer 3: Trading Engine (freqtrade: execution & backtesting)
    ↓ feedback (backtest results)
    ↑ back to Factor Studio as diagnostic reports (human-reviewed)
```

**One-way dependency:** Data Hub → Factor Studio → Risk Gate → Trading Engine. Lower layers do not depend on upper layers.

**Decoupling mechanism:** Factor Studio and freqtrade communicate via file-based signal bus (MVP). All parameters in YAML config, no hardcoded constants except architectural safety rules.

---

## 3. Component Design

### 3.1 Data Hub (Layer 1)

#### Market Collector
- ccxt-based, supports 100+ exchanges
- Data types: OHLCV (1m to 1d), orderbook, trades, funding rate, open interest, exchange netflow
- Markets: Spot + USDT perpetuals
- Multi-symbol batch pulls, rate-limit aware

#### On-Chain Scanner
- Exchange inflow/outflow monitoring (netflow anomaly → insider dump proxy signal)
- Stablecoin mint/burn events (P1)
- TVL tracking for major protocols (P1)
- Vesting contract unlock schedule parsing (P2 — publicly auditable, no address guessing needed)
- Whale wallet tracking and multisig monitoring deferred to P3 (address labeling too unreliable)

#### Community Scanner (P2-P3)
- Twitter/X mention count and engagement (P2)
- Partnership and mainnet upgrade event detection (P2)
- Telegram/Discord/Reddit/NLP sentiment analysis (P3 — high noise, low ROI)

#### News Scanner (P1-P2)
- Exchange listing announcements (P1)
- Crypto news aggregators (P2)
- Regulatory news sentiment (P3)

#### Data Cleaning & Validation (dedicated module)
```yaml
# config/pipeline/cleaning.yaml
cleaning:
  dedup:
    method: keep_last          # Duplicate timestamps → keep last entry
  missing:
    method: forward_fill       # Missing candles → forward fill
    max_fill_gap: 5            # Max 5 consecutive candles to fill
  outlier:
    method: flag_not_drop      # NEVER drop extreme values in crypto
    sigma: 6                   # 6σ → flagged but preserved
  validation:
    price_positive: true
    volume_non_negative: true
    timestamp_monotonic: true
    ohlc_consistent: true      # high >= max(open,close), low <= min(open,close)
```

Extreme values must be preserved — crypto wicks are real data and often the most important signal.

#### Data Pipeline & Store
- Clean and validate (dedup, gap fill, outlier flag, schema validation)
- Normalize: unified schema across all data sources
- Store: **Parquet + DuckDB only** (MVP). No SQLite, no PostgreSQL.
- Versioning: **date-partitioned Parquet files** (`data/btc_usdt_1h/2026-05-01.parquet`)
- Storage is behind `DataStore` interface — can swap implementations without touching downstream code
- PostgreSQL deferred to Phase 3 if needed for live mode

#### Feature Preprocessing
- Technical indicators via ta-lib and pandas-ta
- Rolling statistics, z-score, normalization
- Cross-sectional ranking (multi-symbol)
- Time feature encoding (hour, day-of-week, etc.)
- Feature cache for fast factor iteration

#### Adapter Pattern
All data sources use a thin adapter pattern:
```
New Data Source → Thin Adapter (~50-400 LOC) → Unified Schema → Pipeline → Storage
```
Downstream components (Pipeline, Factor Studio, Risk Gate, freqtrade) require zero changes when adding a new data source.

---

### 3.2 Data Collection Priority

Sorted by real-trading ROI, NOT by architectural completeness:

| Priority | Data | Source | Unlocks |
|----------|------|--------|---------|
| **P0** | OHLCV, funding rate, OI, exchange netflow | ccxt | Both strategies' skeleton |
| **P1** | Stablecoin mint/burn, TVL, listing announcements | DeFiLlama, CryptoPanic | Macro regime context |
| **P2** | Twitter mentions, partnership events, vesting unlock monitoring | Twitter API, news feeds, public tokenomics docs | Sentiment + dilution timing |
| **P3** | Whale tracking, multisig monitoring, Telegram/Discord, NLP | Various | Nice-to-have, terrible ROI |

**f_insider_flag replaced by exchange netflow anomaly detection:** When netflow into exchanges spikes 5σ above baseline after a pump → someone is moving tokens to dump. This proxies the original "team wallet → exchange" idea without needing address labels.

---

### 3.3 Factor Studio (Layer 2)

#### Factor Library
- Factor registry stored as YAML files per strategy
- Categories: momentum, mean-reversion, volume, volatility, on-chain, sentiment, fundamental
- Each factor: name + economic rationale + formula text + parameters
- Version management: **git is the version tracker**. No custom versioning system.
- Factor performance (IC history) stored separately by Evaluator module in Parquet — not coupled to factor definitions

```yaml
# factor_studio/library/pump_coin_factors.yaml
factors:
  - name: f_funding_pressure
    economic_rationale: >
      Extreme negative funding rate means crowded shorts.
      When spot starts pumping, shorts get squeezed — fuel for continuation.
    formula: zscore(funding_rate, window=720) * -1
    params:
      window: 720  # 720 * 15min = 7.5 days
    category: derivatives
```

#### Auto Mining Engine (Inspiration Source — NOT Decision Maker)
Role: scan for data relationships you might have missed. Generate candidates. Never auto-approve.

Defense layers before a mined factor enters the library:
1. **Complexity penalty:** Deeper formula trees / more parameters → fitness penalty. Prefer simple factors.
2. **Multi-regime stability:** IC must be significant and same-direction across bull/bear/ranging markets.
3. **Cross-symbol generalization:** Factor must work on BTC, ETH, and SOL. Single-symbol significance → noise.
4. **Economic plausibility gate (human):** You read the candidate and decide if it makes sense. Uninterpretable → discard.
5. **Mini-live validation:** Final candidates run in paper/small-size for 2-4 weeks to verify factor decay.

Tech: gplearn for genetic programming, LightGBM/sklearn for tree-based feature importance.

#### Factor Evaluator
- IC / Rank IC analysis (with sample size warning for low-frequency strategies)
- Information Ratio (IR)
- Layered backtest (quantile returns)
- Turnover rate analysis
- Factor decay measurement
- Max drawdown by quantile
- Rolling window stability test
- **Sample size annotation:** IC reported with n=XX. Insufficient samples → report labels "insufficient — proceed with caution"

#### Signal Generator
Default method: **IC-weighted linear combination**. Simple, interpretable, cannot overfit on low-frequency sample sizes.

Methods (in order of preference):
1. Equal weight or manual weight (baseline — cannot overfit)
2. IC-weighted linear (adaptive, but parameter count = factor count)
3. Rolling window linear regression (controlled window, same parameter count)
4. LightGBM/Tree ensemble (P2+ only, comparison baseline — never default without 2000+ trade samples)

Non-linear methods are held to a hard rule: sample count must exceed parameter count by 10×. For low-frequency this essentially means they're never the default.

Binary override capability: certain factors (e.g., netflow anomaly after pump) can trigger instant signal regardless of composite score.

Output: standardized signal JSON (see Section 3.5).

#### Factor Manager (Orchestrator)
- Scheduled factor computation (daily/weekly batch)
- Dashboard: factor heatmap, performance ranking (Streamlit)
- **Feedback loop (human-in-the-loop):** System generates diagnostic reports → pushes to Telegram → you review → you /approve /reject /snooze
- Factor weight adjustments: ±0.1 max per change, cooldown period between adjustments (configurable in YAML)

---

### 3.4 Risk Gate (Layer 2.5 — Independent Safety Layer)

**Core principle:** Fail-safe. If Risk Gate process crashes, ALL signals are rejected by default.

Risk Gate is an independent process, separate codebase from Factor Studio and freqtrade.

#### Layer 0: Structural Safety (hardcoded — only 2 rules)
1. Risk Gate is an independent process — not part of Factor Studio, not part of freqtrade
2. Risk Gate crash or config invalid → ALL signals rejected (fail-closed)

These are the only two rules that require a git commit to change.

#### Layer 1: Configurable Risk Rules (all in YAML)
```yaml
# config/risk/<strategy>.yaml
hard_limits:
  max_position_pct: 0.10        # Single position max % of account
  max_total_exposure: 2.0       # Total exposure multiplier
  daily_loss_cap: 0.05          # Auto-flatten when hit
  max_drawdown: 0.40            # Emergency stop
  min_margin_ratio: 1.5         # Don't accept new signals below this

signal_filters:
  min_strength: 0.65            # Reject signals below this
  cooldown_seconds: 900         # Cooldown after exit (same direction)
  blacklist: []                 # Symbols to never trade

factor_adjustment:
  max_weight_change: 0.1        # Per-adjustment weight change limit
  cooldown_days: 14             # Lock period after adjustment
  min_samples_for_adjust: 30    # Don't suggest adjustments with fewer samples
```

Every threshold is user-adjustable. No hardcoded trading parameters.

#### Layer 2: Anomaly Detection (all independently configurable, default off where appropriate)
```yaml
anomaly_detection:
  signal_flood: {enabled: true, window_sec: 10, max_count: 30}
  factor_outlier: {enabled: true, sigma: 6}
  strength_surge: {enabled: false}  # Disabled by default — user can enable
  btc_volatility_pause: {enabled: false}  # Disabled by default
```

Each anomaly detector is independently toggleable and tunable.

---

### 3.5 Trading Engine (Layer 3)

#### Signal Bus (MVP: File-based Polling Only)
Factor Studio writes signals as JSONL. Freqtrade polls the file.

```
Factor Studio → write signal.jsonl (append one line)
              → touch signal.ready (atomic "done writing" flag)
Freqtrade      → poll for signal.ready
              → read & consume new lines
              → archive consumed lines to signal.archive
```

No Redis, no REST API in MVP. File polling handles 10+ signals/day with 5-second polling interval without issue. Redis considered only if signal frequency > 1/min sustained.

#### Signal Format (Interface Contract)
```json
{
  "signal_id": "a1b2c3d4-...",          // UUID — full audit trail
  "timestamp": "2026-05-12T08:15:00Z",
  "symbol": "TOKEN/USDT",
  "signal": "SELL",
  "strength": 0.82,                      // 0.0–1.0 normalized confidence
  "position": 0.5,                       // Target position (0.0 = close all)
  "stop_loss": 0.85,                     // Optional — strategy-specific SL price
  "take_profit": 1.42,                   // Optional — strategy-specific TP price
  "strategy": "alpha_listing",
  "factors": {
    "f_fundamental_score": 0.45,
    "f_valuation_gap": 0.88,
    "f_insider_proxy": 0.0
  },
  "metadata": {
    "timeframe": "15m",
    "expires_at": "2026-05-12T08:30:00Z"
  }
}
```

- `signal_id` (required): UUID for full-chain traceability — debug any issue end-to-end
- `stop_loss` / `take_profit` (optional): Strategy-custom SL/TP prices. If absent, Risk Gate applies default formula (e.g., ATR × 2 SL / ATR × 3 TP)
- `entry_price` intentionally NOT included — execution price is determined at execution time, not signal generation time

#### Human-in-the-Loop Feedback Loop
1. Factor Studio → Signal → Risk Gate → Freqtrade (backtest or live)
2. Trade Log → Performance Analyzer → per-signal PnL breakdown + per-factor IC (with sample size warnings)
3. System → Telegram: diagnostic report + estimated impact if factor adjusted
4. **You review** → `/approve` or `/reject` or `/snooze 7d`
5. If approved → adjust weight (±0.1 max) or replace factor → cooldown lock starts
6. All changes logged with timestamp, reason, before/after values

System only has suggestion authority. You hold decision authority.

---

## 4. Deployment Modes

| Mode | Data | Storage | Execution | Command |
|------|------|---------|-----------|---------|
| Dev | Hourly batch, small symbol set | Parquet + DuckDB | Backtest only | `make dev` |
| Research | Backfill historical, full symbol set | Parquet + DuckDB | Backtest + hyperopt + walk-forward | `make research` |
| Live | Real-time + batch | Parquet + DuckDB (file signal bus) | Live trading | `make live` |

PostgreSQL and Redis deferred. MVP uses Parquet + DuckDB + file-based signal bus in all modes.

---

## 5. Directory Structure

```
quant/
├── data_hub/            # Layer 1
│   ├── collectors/       #   Market, OnChain, Sentiment collectors
│   ├── pipeline/         #   Cleaner, Validator, Store
│   └── features/         #   Feature preprocessing
│
├── factor_studio/        # Layer 2
│   ├── library/          #   Factor registry (YAML per strategy)
│   ├── mining/           #   Auto mining engine (candidate generator)
│   ├── evaluation/       #   IC, IR, stability tests
│   └── signal/           #   Signal generator
│
├── risk_gate/            # Layer 2.5 (independent process)
│   ├── gate.py           #   Main gate (fail-closed)
│   ├── rules.py          #   Rule engine (Layer 0/1/2)
│   └── config/           #   Per-strategy risk YAML
│
├── trading/              # Layer 3 (freqtrade integration)
│   ├── strategies/       #   Freqtrade strategy files
│   ├── signal_receiver/  #   Signal file poller → freqtrade bridge
│   └── config/           #   Freqtrade configs per mode
│
├── adapters/             # Thin adapters for data sources
│   ├── alpha_klines.py   #   BN Alpha klines adapter
│   ├── polymarket.py     #   Polymarket prediction adapter
│   ├── rootdata.py       #   RootData fundamental adapter
│   └── ...
│
├── contracts.py          # Global interface definitions (schemas, protocols)
├── config/               # Per-mode YAML configs
├── data/                 # Date-partitioned Parquet files
├── tests/                # One test file per module
└── notebooks/            # Jupyter for exploration
```

---

## 6. Development Roadmap

### Phase 1: Foundation (~2 weeks)
**Goal:** Data flows end-to-end. One strategy running in backtest.

- **Data Hub (P0 only):** CCXT Market Collector (BTC, ETH, SOL), Data Cleaning & Validation, Pipeline (Parquet + DuckDB, date-partitioned), Feature Preprocessing (ta-lib), Alpha klines adapter
- **Factor Studio:** Manual factor library YAML (5-10 factors), IC-weighted linear Signal Generator, Basic Evaluator (IC, quantile returns, sample size warnings)
- **Risk Gate:** File-based gate with Layer 0 structural safety + Layer 1 configurable rules
- **Trading:** Freqtrade setup + config, Signal Receiver (file polling with .ready flag), Backtest one strategy end-to-end

### Phase 2: Factor Engine (~3 weeks)
**Goal:** Full factor research capability. Pump coin detector + Alpha listing strategies.

- **Data Hub (P1-P2):** Stablecoin/TVL/listing data, Twitter adapter, vesting unlock monitor
- **Factor Studio:** Full Factor Evaluator (IR, decay, stability, multi-regime), Auto Mining Engine (candidate generator with all defense layers), Factor Manager dashboard (Streamlit)
- **Trading:** Walk-forward backtest pipeline, Human-in-loop feedback loop (Telegram bot), Paper trading mode

### Phase 3: Production (~2 weeks)
**Goal:** Live trading with full risk management.

- **Data Hub:** Real-time data streaming, Data quality monitoring
- **Factor Studio:** Scheduled signal generation, Factor decay auto-alert, Strategy A/B testing
- **Risk Gate:** All Layer 2 anomaly detectors enabled and tuned, Telegram alerts
- **Trading:** Live trading with emergency stop, Performance dashboard

### Phase 4: Advanced (ongoing)
- DL factor generation, DEX data, order flow / liquidations, cross-chain arbitrage
- Ensemble meta-learning, regime-switching models, portfolio optimization
- Multi-exchange execution, smart order routing

---

## 7. Validated Strategy Examples

### Pump Coin Detector
Factors across 5 data dimensions:
- Derivatives: f_funding_pressure, f_oi_price_divergence
- Technical: f_pump_continuation, f_volatility_regime
- On-chain proxy: f_netflow_anomaly (exchange inflow spike → insider dump proxy)
- Social (P2): f_social_velocity, f_social_sentiment
- News (P2): f_catalyst_score

### Alpha Listing Sell Strategy
Factors across multiple data dimensions:
- Fundamental: f_fundamental_score
- Tokenomics: f_dilution_risk, f_unlock_proximity
- Valuation: f_valuation_gap (floor = min(VC cost, presale, polymarket_floor); target = max(polymarket_optimistic, comparable_FDV))
- Market: f_market_regime
- On-chain proxy: f_netflow_anomaly (exchange inflow spike = binary sell signal)
- Technical (15-min): f_pump_decay, f_volume_climax

Both strategies validated against the architecture — all factors map to existing components; new data sources require only thin adapters.

---

## 8. Tech Stack

| Component | Technology |
|-----------|-----------|
| Market data | ccxt (v4.4.50) |
| On-chain data | Etherscan API, BscScan API, DeFiLlama |
| News/Sentiment | CryptoPanic API, Twitter API |
| Valuation | Polymarket API, RootData, CoinGecko |
| Storage | Parquet + DuckDB (all modes) |
| Indicators | ta-lib, pandas-ta |
| Factor mining | gplearn, scikit-learn, LightGBM |
| Stats | scipy, statsmodels |
| Execution/Backtest | freqtrade |
| Dashboard | Streamlit, matplotlib, seaborn |
| Alerts | Telegram Bot |

---

## 9. Key Design Decisions & Philosophy

1. **Hybrid architecture:** Factor research and data independent from execution. Best tools for each job. Not freqtrade-only, not fully custom.
2. **Adapter pattern for data sources:** Every data source is a thin adapter producing unified schema. Zero downstream changes.
3. **Signal bus decoupling:** Factor Studio and freqtrade communicate through file-based JSONL signals (MVP). Clean interface, independent evolution.
4. **Human-in-the-loop (critical):** System suggests, human decides. No autonomous parameter changes. Full audit trail.
5. **MVP-first engineering:** Parquet+DuckDB (no SQLite), file polling (no Redis/REST), date-partitioned files (no versioning system). Add complexity only when proven necessary.
6. **All parameters configurable:** Only 2 structural safety rules are hardcoded (process isolation, fail-closed on crash). Every trading threshold, limit, and switch is YAML-configurable.
7. **Extreme values preserved:** Crypto wicks, flash crashes, funding spikes are real data — flag but never drop. Your strategies depend on detecting extremes.
8. **Simple linear synthesis preferred:** Low-frequency sample sizes cannot support complex nonlinear models without overfitting. IC-weighted linear is the default.
9. **Phased delivery by real ROI:** P0 data first (what makes strategies tradeable). P3 data last (what adds noise and maintenance burden). Each phase produces standalone value.
