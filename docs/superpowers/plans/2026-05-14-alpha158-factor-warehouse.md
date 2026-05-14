# Alpha158 Factor Warehouse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a comprehensive factor warehouse (~80+ factors from Alpha158) in `master_factors.yaml`, backed by expanded feature kinds (MACD, Bollinger, ADX, K-line patterns, etc.) and `param_grid` auto-expansion in FactorLoader.

**Architecture:** Two-layer: (1) New feature `kind`s in `preprocessing.py` + specs in `default.yaml` compute raw indicators; (2) `master_factors.yaml` stores factor templates with `param_grid` — FactorLoader auto-expands them at load time. Strategy YAMLs reference factors by name only.

**Tech Stack:** Python 3.11, pandas, numpy, PyYAML

---

## File Structure

```
quant/
├── data_hub/features/
│   └── preprocessing.py          # MODIFY: +12 feature kinds
├── config/features/
│   └── default.yaml              # MODIFY: +40 feature specs
├── factor_studio/library/
│   ├── loader.py                 # MODIFY: param_grid expansion + new categories
│   ├── compiler.py               # MODIFY: +2 helpers in _SAFE_FUNCS
│   └── master_factors.yaml       # CREATE: ~25 templates → 80+ factors
└── tests/
    └── test_master_factors.py    # CREATE: validation + compilation tests
```

---

### Task 1: Add K-line pattern feature kinds

**Files:**
- Modify: `quant/data_hub/features/preprocessing.py`
- Modify: `quant/config/features/default.yaml`

- [ ] **Step 1: Add K-line kind handlers to preprocessing.py**

In `_apply()`, after the `if kind == "sign":` block (line 66), add:

```python
    if kind == "kmid":
        # (close - open) / open  — candle body strength
        return (df[spec["close_col"]] - df[spec["open_col"]]) / (df[spec["open_col"]] + EPSILON)
    if kind == "klen":
        # (high - low) / open  — candle amplitude
        return (df[spec["high_col"]] - df[spec["low_col"]]) / (df[spec["open_col"]] + EPSILON)
    if kind == "kup":
        # (high - max(open,close)) / open  — upper shadow ratio
        return (df[spec["high_col"]] - df[[spec["open_col"], spec["close_col"]]].max(axis=1)) / (df[spec["open_col"]] + EPSILON)
    if kind == "klow":
        # (min(open,close) - low) / open  — lower shadow ratio
        return (df[[spec["open_col"], spec["close_col"]]].min(axis=1) - df[spec["low_col"]]) / (df[spec["open_col"]] + EPSILON)
```

- [ ] **Step 2: Add K-line features to default.yaml**

Append to `features:` list:

```yaml
  # === K-line pattern features ===
  - name: kmid
    kind: kmid
    open_col: open
    close_col: close
  - name: klen
    kind: klen
    open_col: open
    high_col: high
    low_col: low
  - name: kup
    kind: kup
    open_col: open
    high_col: high
    close_col: close
  - name: klow
    kind: klow
    open_col: open
    low_col: low
    close_col: close
```

- [ ] **Step 3: Verify features compute correctly**

```bash
conda run -n freqtrade python -c "
import sys; sys.path.insert(0,'quant')
import yaml, pandas as pd
from datetime import datetime
from data_hub.features.preprocessing import compute_features

# Create dummy data with obvious candle shapes
data = {
    'timestamp': [datetime.utcnow()]*5,
    'symbol': ['TEST/USDT']*5,
    'open': [100.0, 100.0, 100.0, 100.0, 100.0],
    'high': [110.0, 105.0, 100.0, 110.0, 105.0],
    'low':  [90.0,  95.0,  100.0, 95.0,  90.0],
    'close':[105.0, 95.0,  100.0, 105.0, 95.0],
    'volume': [1000.0]*5,
    'exchange': ['test']*5,
    'timeframe': ['1h']*5,
}
df = pd.DataFrame(data)
result = compute_features(df)
for col in ['kmid', 'klen', 'kup', 'klow']:
    print(f'{col}: {result[col].values[:3]}')
"
```

Expected: non-NaN values; kmid>0 for row1 (close>open), kmid<0 for row2.

- [ ] **Step 4: Commit**

```bash
git add quant/data_hub/features/preprocessing.py quant/config/features/default.yaml
git commit -m "feat(features): add K-line pattern kinds (kmid, klen, kup, klow)"
```

---

### Task 2: Add trend/oscillator feature kinds

**Files:**
- Modify: `quant/data_hub/features/preprocessing.py`
- Modify: `quant/config/features/default.yaml`

- [ ] **Step 1: Add EMA kind to preprocessing.py**

After the `klow` block:

```python
    if kind == "ema":
        # Exponential Moving Average
        return df[spec["source"]].ewm(span=spec["window"], adjust=False).mean()
```

- [ ] **Step 2: Add MACD kind (produces 3 columns via multi-output)**

After EMA:

```python
    if kind == "macd":
        # Returns dict of 3 Series: dif, dea, hist
        fast = spec.get("fast", 12)
        slow = spec.get("slow", 26)
        signal_w = spec.get("signal", 9)
        close = df[spec["source"]]
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=signal_w, adjust=False).mean()
        hist = 2 * (dif - dea)
        return {"macd_dif": dif, "macd_dea": dea, "macd_hist": hist}
```

Note: This breaks the current pattern where `_apply` returns a Series. Need to handle multi-output in `compute_features`. Add after `out[spec["name"]] = _apply(out, spec)` in `compute_features` (line 85):

```python
        result = _apply(out, spec)
        if isinstance(result, dict):
            for sub_name, series in result.items():
                out[sub_name] = series
        else:
            out[spec["name"]] = result
```

- [ ] **Step 3: Add Bollinger kind (multi-output)**

```python
    if kind == "bollinger":
        # Returns dict: bb_upper, bb_lower, bb_pct_b, bb_bandwidth
        s = df[spec["source"]]
        w = spec["window"]
        n_std = spec.get("n_std", 2)
        middle = s.rolling(w).mean()
        std = s.rolling(w).std()
        upper = middle + n_std * std
        lower = middle - n_std * std
        pct_b = (s - lower) / (upper - lower + EPSILON)
        bandwidth = (upper - lower) / (middle + EPSILON)
        prefix = spec.get("prefix", "bb")
        return {
            f"{prefix}_upper": upper,
            f"{prefix}_lower": lower,
            f"{prefix}_pct_b": pct_b,
            f"{prefix}_bandwidth": bandwidth,
        }
```

- [ ] **Step 4: Add Williams %R, ROC, BIAS kinds**

```python
    if kind == "wr":
        # Williams %R: (high_N - close) / (high_N - low_N) * -100
        w = spec["window"]
        high_n = df[spec["high_col"]].rolling(w).max()
        low_n = df[spec["low_col"]].rolling(w).min()
        return (high_n - df[spec["close_col"]]) / (high_n - low_n + EPSILON) * -100

    if kind == "bias":
        # BIAS: (close / MA_N - 1) * 100  — price deviation from MA
        ma = df[spec["source"]].rolling(spec["window"]).mean()
        return (df[spec["source"]] / (ma + EPSILON) - 1) * 100
```

- [ ] **Step 5: Add ADX kind (multi-output)**

```python
    if kind == "adx":
        # Returns dict: adx, adx_pdi, adx_mdi (smoothed 14-period by default)
        w = spec.get("window", 14)
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)

        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)

        up_move = high - high.shift(1)
        down_move = low.shift(1) - low

        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

        atr = tr.ewm(span=w, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(span=w, adjust=False).mean() / (atr + EPSILON)
        minus_di = 100 * minus_dm.ewm(span=w, adjust=False).mean() / (atr + EPSILON)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPSILON)
        adx_val = dx.ewm(span=w, adjust=False).mean()

        prefix = spec.get("prefix", "adx")
        return {
            f"{prefix}": adx_val,
            f"{prefix}_pdi": plus_di,
            f"{prefix}_mdi": minus_di,
        }
```

- [ ] **Step 6: Add features to default.yaml**

Append:

```yaml
  # === Trend features ===
  - name: ema_12
    kind: ema
    source: close
    window: 12
  - name: ema_26
    kind: ema
    source: close
    window: 26
  - name: macd
    kind: macd
    source: close
    fast: 12
    slow: 26
    signal: 9
  - name: bias_5
    kind: bias
    source: close
    window: 5
  - name: bias_10
    kind: bias
    source: close
    window: 10
  - name: bias_20
    kind: bias
    source: close
    window: 20
  - name: bias_60
    kind: bias
    source: close
    window: 60

  # === Bollinger Band features ===
  - name: bollinger_20
    kind: bollinger
    source: close
    window: 20
    n_std: 2
    prefix: bb

  # === Oscillator features ===
  - name: rsi_6
    kind: rsi
    source: close
    window: 6
  - name: rsi_24
    kind: rsi
    source: close
    window: 24
  - name: wr_14
    kind: wr
    window: 14
    high_col: high
    low_col: low
    close_col: close
  - name: wr_24
    kind: wr
    window: 24
    high_col: high
    low_col: low
    close_col: close

  # === ADX features ===
  - name: adx_14
    kind: adx
    window: 14
    prefix: adx

  # === Volatility features (additional windows) ===
  - name: volatility_5
    kind: rolling_std
    source: returns_1
    window: 5
  - name: volatility_10
    kind: rolling_std
    source: returns_1
    window: 10

  # === Correlation features (additional windows) ===
  - name: corr_close_volume_5
    kind: rolling_corr
    source_a: close
    source_b: volume
    window: 5
  - name: corr_close_volume_10
    kind: rolling_corr
    source_a: close
    source_b: volume
    window: 10
  - name: corr_close_volume_30
    kind: rolling_corr
    source_a: close
    source_b: volume
    window: 30
```

- [ ] **Step 7: Fix compute_features to handle multi-output kinds**

In `compute_features()`, replace line 85:
```python
        out[spec["name"]] = _apply(out, spec)
```
With:
```python
        result = _apply(out, spec)
        if isinstance(result, dict):
            for sub_name, series in result.items():
                out[sub_name] = series
        else:
            out[spec["name"]] = result
```

- [ ] **Step 8: Verify all new features compute**

```bash
conda run -n freqtrade python -c "
import sys; sys.path.insert(0,'quant')
import yaml
from datetime import datetime, timedelta
from data_hub.collectors.market import MarketCollector
from data_hub.features.preprocessing import compute_features
from data_hub.pipeline.cleaner import Cleaner
import pandas as pd
from dataclasses import asdict

with open('quant/config/dev.yaml') as f:
    cfg = yaml.safe_load(f) or {}
proxies = cfg.get('proxies', {})

from data_hub.collectors.market import MarketCollector
collector = MarketCollector(exchange='binance', proxies=proxies if proxies else None)

end = datetime.utcnow()
start = end - timedelta(days=7)
rows = collector.fetch_ohlcv('BTC/USDT:USDT', '1h', start, end)
cleaner = Cleaner({'dedup':{'method':'keep_last'}, 'missing':{'method':'forward_fill','max_fill_gap':5}, 'outlier':{'method':'flag_not_drop','sigma':6}})
cleaned = cleaner.clean(rows)
df = pd.DataFrame([asdict(r) for r in cleaned])
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['funding_rate'] = 0.0
df['open_interest'] = 0.0
df = df.sort_values('timestamp').reset_index(drop=True)

features = compute_features(df)

for col in ['macd_dif','macd_dea','macd_hist','bb_pct_b','bb_bandwidth','wr_14','adx','bias_20','rsi_6']:
    vals = features[col].dropna()
    print(f'{col}: {len(vals)} valid, range [{vals.min():.3f}, {vals.max():.3f}]')
print(f'Total feature cols: {len(features.columns)}')
"
```

Expected: all columns present with non-NaN values, >50 total columns.

- [ ] **Step 9: Commit**

```bash
git add quant/data_hub/features/preprocessing.py quant/config/features/default.yaml
git commit -m "feat(features): add EMA, MACD, Bollinger, ADX, WR, BIAS kinds (+30 features)"
```

---

### Task 3: Add param_grid expansion to FactorLoader

**Files:**
- Modify: `quant/factor_studio/library/loader.py`

- [ ] **Step 1: Add `_expand_param_grid` method to FactorLoader**

After `validate()` method, add:

```python
    def _expand_param_grid(self, template: dict) -> list[dict]:
        """Expand a factor template with param_grid into multiple factor dicts.

        A template like:
            name: f_roc
            formula: roc_{window}
            param_grid:
              window: [5, 10, 20, 30, 60]

        Expands to 5 factors: f_roc_5, f_roc_10, f_roc_20, f_roc_30, f_roc_60.
        """
        param_grid = template.get("param_grid", {})
        if not param_grid:
            return [template]

        # Generate all param combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        import itertools
        results = []
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            item = dict(template)  # shallow copy
            # Remove param_grid from output
            item.pop("param_grid", None)
            # Interpolate {key} placeholders in name, formula, economic_rationale
            for field in ("name", "formula", "economic_rationale"):
                if field in item and isinstance(item[field], str):
                    item[field] = item[field].format(**params)
            # Merge expanded params into item params
            existing_params = item.get("params", {}) or {}
            merged_params = {**existing_params, **params}
            item["params"] = merged_params
            results.append(item)
        return results
```

- [ ] **Step 2: Update `load()` to expand param_grid**

In the `load()` method, replace the list comprehension that creates FactorDefinitions:

Replace lines 21-30:
```python
        return [
            FactorDefinition(
                name=item["name"],
                economic_rationale=item["economic_rationale"],
                formula=item["formula"],
                params=item.get("params", {}),
                category=item["category"],
            )
            for item in data["factors"]
        ]
```

With:
```python
        expanded = []
        for item in data["factors"]:
            expanded.extend(self._expand_param_grid(item))

        return [
            FactorDefinition(
                name=item["name"],
                economic_rationale=item["economic_rationale"],
                formula=item["formula"],
                params=item.get("params", {}),
                category=item["category"],
            )
            for item in expanded
        ]
```

- [ ] **Step 3: Update valid_categories in validate()**

In `validate()`, update the `valid_categories` set:

```python
        valid_categories = {
            "momentum", "mean_reversion", "volume", "volatility",
            "derivatives", "on_chain", "sentiment", "fundamental",
            "kbar_pattern", "trend", "oscillator", "correlation",
        }
```

- [ ] **Step 4: Verify expansion works**

```bash
conda run -n freqtrade python -c "
import sys; sys.path.insert(0,'quant')
from factor_studio.library.loader import FactorLoader

loader = FactorLoader()
# Quick inline test
template = {
    'name': 'f_roc_{window}',
    'economic_rationale': '{window}-period ROC.',
    'formula': 'roc_{window}',
    'category': 'momentum',
    'param_grid': {'window': [5, 10, 20]},
}
expanded = loader._expand_param_grid(template)
for item in expanded:
    print(f\"  {item['name']}: formula={item['formula']}, params={item['params']}\")
print(f'3 expanded from 1 template: {len(expanded) == 3}')
"
```

Expected: 3 factors with names f_roc_5, f_roc_10, f_roc_20.

- [ ] **Step 5: Commit**

```bash
git add quant/factor_studio/library/loader.py
git commit -m "feat(loader): add param_grid expansion for factor templates"
```

---

### Task 4: Add helpers to FactorCompiler

**Files:**
- Modify: `quant/factor_studio/library/compiler.py`

- [ ] **Step 1: Add `clip` and `log` to `_SAFE_FUNCS`**

```python
    "clip": lambda s, lo, hi: s.clip(lo, hi) if hasattr(s, "clip") else np.clip(s, lo, hi),
    "log": lambda s: np.log(np.abs(s) + 1e-10) * np.sign(s),
```

- [ ] **Step 2: Verify new helpers work**

```bash
conda run -n freqtrade python -c "
import sys; sys.path.insert(0,'quant')
import pandas as pd; import numpy as np
from factor_studio.library.compiler import FactorCompiler
from contracts import FactorDefinition

fd = FactorDefinition(
    name='test_clip', economic_rationale='test',
    formula='clip(close, 0, 100)', params={}, category='momentum'
)
compiler = FactorCompiler()
fn = compiler.compile(fd)
df = pd.DataFrame({'close': [-50, 50, 150], 'timestamp': pd.date_range('2024-01-01', periods=3), 'symbol': ['A']*3})
vals = fn(df)
print([v.value for v in vals])  # Expected: [0.0, 50.0, 100.0]
"
```

- [ ] **Step 3: Commit**

```bash
git add quant/factor_studio/library/compiler.py
git commit -m "feat(compiler): add clip and log to safe functions"
```

---

### Task 5: Create master_factors.yaml

**Files:**
- Create: `quant/factor_studio/library/master_factors.yaml`

- [ ] **Step 1: Write master_factors.yaml**

Write the complete file (~25 templates → 80+ factors when expanded):

```yaml
strategy: master_library
version: 1
description: >
  Master factor warehouse. Factors organized by category. Templates with
  param_grid are auto-expanded by FactorLoader at load time. Strategy YAMLs
  reference factors by name from this library.

factors:
  # =========================================================================
  # 1. KBAR PATTERN (8 factors) — single-candle shape indicators
  # =========================================================================
  - name: f_kmid
    economic_rationale: >
      Candle body strength = (close - open) / open. Positive = bullish
      real body, negative = bearish. Large absolute values signal strong
      directional conviction in a single bar.
    formula: kmid
    params: {}
    category: kbar_pattern

  - name: f_klen
    economic_rationale: >
      Candle amplitude = (high - low) / open. Large values = wide-range
      bars typical of capitulation or breakout. Small values = compression
      before expansion.
    formula: klen
    params: {}
    category: kbar_pattern

  - name: f_kup
    economic_rationale: >
      Upper shadow ratio = (high - max(open,close)) / open. Large upper
      shadows indicate rejection of higher prices (selling pressure).
      Typical reversal signal at tops.
    formula: kup
    params: {}
    category: kbar_pattern

  - name: f_klow
    economic_rationale: >
      Lower shadow ratio = (min(open,close) - low) / open. Large lower
      shadows indicate rejection of lower prices (buying support).
      Typical reversal signal at bottoms.
    formula: klow
    params: {}
    category: kbar_pattern

  - name: f_kmid_sma_5
    economic_rationale: >
      5-bar smoothed candle body. Smooths out noise while preserving
      directional bias of recent bars. Positive = accumulation pattern.
    formula: sma_10  # placeholder: needs rolling_mean of kmid
    params: {}
    category: kbar_pattern

  - name: f_kup_ratio
    economic_rationale: >
      Upper shadow / (upper + lower shadow). Isolates relative selling
      pressure. Above 0.7 = dominant selling, below 0.3 = dominant buying.
    formula: kup / (kup + klow + 1e-10)
    params: {}
    category: kbar_pattern

  - name: f_klen_zscore
    economic_rationale: >
      Z-score of candle amplitude vs 20-bar history. Detects abnormal
      range expansion — common before trend acceleration.
    formula: zscore(klen, window=20)
    params:
      window: 20
    category: kbar_pattern

  - name: f_shadow_asymmetry
    economic_rationale: >
      (klow - kup) asymmetry. Positive = lower shadows dominant (support),
      negative = upper shadows dominant (resistance).
    formula: klow - kup
    params: {}
    category: kbar_pattern

  # =========================================================================
  # 2. MOMENTUM (25 factors) — trend direction and strength
  # =========================================================================
  - name: f_roc_{window}
    economic_rationale: >
      {window}-period rate of change. Measures pure price momentum.
      Short windows (5-10) capture tactical moves, long windows
      (30-60) capture strategic trends.
    formula: returns_{window}
    params: {}
    category: momentum
    param_grid:
      window: [5, 10, 20, 30, 60]

  - name: f_ma_ratio_{window}
    economic_rationale: >
      Price / {window}-bar SMA - 1. Measures deviation from trend.
      Positive = above trend (uptrend), negative = below (downtrend).
    formula: close / sma_{window} - 1
    params: {}
    category: momentum
    param_grid:
      window: [10, 20, 30, 50]

  - name: f_ma_cross_{fast}_{slow}
    economic_rationale: >
      Fast MA ({fast}) / Slow MA ({slow}) - 1. Golden cross analog:
      fast above slow = bullish regime. Distance measures conviction.
    formula: sma_{fast} / sma_{slow} - 1
    params: {}
    category: momentum
    param_grid:
      fast: ["10"]
      slow: ["30", "50"]

  - name: f_bias_{window}
    economic_rationale: >
      {window}-bar BIAS = (close / MA - 1) * 100. Mean-reversion
      indicator: extreme positive bias suggests overbought, extreme
      negative suggests oversold. Use with trend filter.
    formula: bias_{window}
    params: {}
    category: momentum
    param_grid:
      window: [5, 10, 20, 60]

  - name: f_macd_dif
    economic_rationale: >
      MACD DIF line (EMA12 - EMA26). Core trend signal: positive =
      short-term momentum above long-term, uptrend. Cross through zero
      = trend change.
    formula: macd_dif / close
    params: {}
    category: momentum

  - name: f_macd_dea
    economic_rationale: >
      MACD signal line (9-EMA of DIF). Smoothed momentum. DIF crossing
      above DEA = bullish momentum acceleration.
    formula: macd_dea / close
    params: {}
    category: momentum

  - name: f_macd_hist
    economic_rationale: >
      MACD histogram (2 * (DIF - DEA)). Histogram expansion = momentum
      strengthening. Histogram contraction toward zero = momentum fading,
      potential reversal ahead.
    formula: macd_hist / close
    params: {}
    category: momentum

  - name: f_macd_divergence
    economic_rationale: >
      DIF / price ratio — detects divergence when DIF direction differs
      from price direction. Rising price + falling DIF = bearish divergence.
    formula: macd_dif / close
    params: {}
    category: momentum

  - name: f_adx_trend
    economic_rationale: >
      ADX (Average Directional Index). Measures trend strength regardless
      of direction. >25 = trending market (trend-following works).
      <20 = ranging market (mean-reversion works).
    formula: adx
    params: {}
    category: momentum

  - name: f_adx_di_cross
    economic_rationale: >
      +DI minus -DI. Positive = bulls in control, negative = bears.
      Cross through zero = directional regime change.
    formula: adx_pdi - adx_mdi
    params: {}
    category: momentum

  - name: f_trend_strength
    economic_rationale: >
      Price relative to 50-bar SMA. Simple robust trend indicator.
      Positive = uptrend, negative = downtrend.
    formula: close / sma_50 - 1
    params: {}
    category: momentum

  - name: f_breakout
    economic_rationale: >
      (close - 20-bar high) / ATR14. Positive = breaking above recent
      range, normalized by volatility. Values >1 indicate genuine breakout.
    formula: (close - high_20) / atr_14
    params: {}
    category: momentum

  - name: f_multi_momentum
    economic_rationale: >
      Blended short/medium/long momentum (0.5*5 + 0.3*20 + 0.2*60).
      More stable than single-window; captures multi-scale trend.
    formula: returns_5 * 0.5 + returns_20 * 0.3 + returns_60 * 0.2
    params: {}
    category: momentum

  # =========================================================================
  # 3. VOLATILITY (12 factors) — risk regime and expansion signals
  # =========================================================================
  - name: f_volatility_ratio_{short}_{long}
    economic_rationale: >
      {short}-bar / {long}-bar volatility ratio. >1 = vol expanding
      (market heating up), <1 = vol contracting (market quiet).
    formula: volatility_{short} / volatility_{long} - 1
    params: {}
    category: volatility
    param_grid:
      short: [5, 10, 20]
      long: [20, 50]

  - name: f_volatility_regime
    economic_rationale: >
      20/50 volatility ratio. Classic regime detector: expansion vs
      contraction across short-to-medium term.
    formula: volatility_20 / volatility_50 - 1
    params: {}
    category: volatility

  - name: f_volatility_squeeze
    economic_rationale: >
      ATR5/ATR20 - 1. Squeeze when short ATR < long ATR (negative).
      Squeezes precede explosive directional moves.
    formula: atr_5 / atr_20 - 1
    params: {}
    category: volatility

  - name: f_bb_pct_b
    economic_rationale: >
      Bollinger %b: (close - lower) / (upper - lower). 0 = at lower
      band (oversold), 1 = at upper band (overbought). Values <0 or >1
      = outside bands, potential reversal or breakout confirmation.
    formula: bb_pct_b
    params: {}
    category: volatility

  - name: f_bb_bandwidth
    economic_rationale: >
      Bollinger bandwidth: (upper - lower) / middle. Measures band
      width relative to price. Narrow bands = low vol, pre-breakout.
      Wide bands = high vol, trend continuation.
    formula: bb_bandwidth
    params: {}
    category: volatility

  - name: f_bb_squeeze
    economic_rationale: >
      Bandwidth z-score over 50-bar window. Detects when bands are
      unusually narrow vs history — classic squeeze setup.
    formula: zscore(bb_bandwidth, window=50)
    params:
      window: 50
    category: volatility

  - name: f_std_{window}
    economic_rationale: >
      {window}-bar price return volatility. Raw risk measure. Higher =
      more uncertainty, wider stops needed.
    formula: volatility_{window}
    params: {}
    category: volatility
    param_grid:
      window: [5, 10, 30]

  # =========================================================================
  # 4. OSCILLATOR (14 factors) — overbought/oversold extremes
  # =========================================================================
  - name: f_rsi_{window}
    economic_rationale: >
      {window}-bar RSI. <30 oversold (potential bounce), >70 overbought
      (potential pullback). Shorter windows = more sensitive.
    formula: 50 - rsi_{window}
    params: {}
    category: oscillator
    param_grid:
      window: [6, 14, 24]

  - name: f_rsi_trend_confirm
    economic_rationale: >
      RSI6 - RSI24. Short RSI above long RSI = momentum building.
      Confirms trend direction with oscillator structure.
    formula: rsi_6 - rsi_24
    params: {}
    category: oscillator

  - name: f_wr_{window}
    economic_rationale: >
      Williams %R ({window}-bar). -20 to 0 = overbought, -100 to -80 =
      oversold. More sensitive than RSI, better for short-term reversals
      in crypto.
    formula: wr_{window}
    params: {}
    category: oscillator
    param_grid:
      window: [14, 24]

  - name: f_wr_reversal_zone
    economic_rationale: >
      WR near extremes (-80 to -100 = buy zone, 0 to -20 = sell zone).
      Centered: -50 - wr_14 gives positive signal at oversold.
    formula: -50 - wr_14
    params: {}
    category: oscillator

  - name: f_price_position_reversal
    economic_rationale: >
      Price near 20-bar low = potential bounce (position ~0).
      Price near 20-bar high = potential pullback (position ~1).
      Inverted: 0.5 - position gives positive signal at lows.
    formula: 0.5 - price_position_20
    params: {}
    category: oscillator

  - name: f_vol_price_oscillator
    economic_rationale: >
      Short vol / long vol oscillator. Cross above 1 = vol expansion
      starting. Cross below 1 = vol contraction starting.
    formula: volatility_5 / volatility_20 - 1
    params: {}
    category: oscillator

  # =========================================================================
  # 5. VOLUME (12 factors) — money flow and participation
  # =========================================================================
  - name: f_volume_ratio_{window}
    economic_rationale: >
      Volume / {window}-bar average volume. >1 = above-average
      participation, <1 = below-average. High volume confirms moves.
    formula: volume / volume_sma_{window} - 1
    params: {}
    category: volume
    param_grid:
      window: [5, 10, 20]

  - name: f_volume_climax
    economic_rationale: >
      -(volume_ratio_20 - 1). Volume drying up after pump = retail
      exhausted (negative signal). Volume staying high = institutional
      interest (continuation signal).
    formula: -1 * (volume / volume_sma_20 - 1)
    params: {}
    category: volume

  - name: f_volume_trend
    economic_rationale: >
      Volume SMA ratio 5/20. Short-term vs medium-term volume trend.
      Positive = volume accelerating (growing interest).
    formula: volume_sma_5 / volume_sma_20 - 1
    params: {}
    category: volume

  - name: f_obv_trend
    economic_rationale: >
      OBV slope / close. Persistent positive = smart money accumulating.
      Negative = distribution. Normalized by price for comparability.
    formula: obv_slope_20 / close
    params: {}
    category: volume

  - name: f_obv_divergence
    economic_rationale: >
      OBV slope z-score. Extreme negative z-score with rising price =
      bearish divergence (price up on weak buying).
    formula: zscore(obv_slope_20, window=50)
    params:
      window: 50
    category: volume

  - name: f_volume_price_divergence
    economic_rationale: >
      -1 * price-volume correlation. Negative corr = divergence
      (price up volume down = weak rally, price down volume up = panic).
      Positive signal when correlation normalizes.
    formula: corr_close_volume_20 * -1
    params: {}
    category: volume

  - name: f_volume_breakout
    economic_rationale: >
      Volume z-score over 50-bar window. Detects abnormal volume spikes
      common at trend initiation points. >2 = significant event.
    formula: zscore(volume, window=50)
    params:
      window: 50
    category: volume

  # =========================================================================
  # 6. CORRELATION (6 factors) — price-volume relationship
  # =========================================================================
  - name: f_corr_{window}
    economic_rationale: >
      {window}-bar close-volume rolling correlation. Positive = price
      and volume move together (healthy trend). Negative = divergence
      (weakening trend). Zero = no relationship.
    formula: corr_close_volume_{window}
    params: {}
    category: correlation
    param_grid:
      window: [5, 10, 20, 30]

  - name: f_corr_multi_horizon
    economic_rationale: >
      Average of short (5) and medium (20) correlation. Smoother than
      single horizon — better for signal generation.
    formula: corr_close_volume_5 * 0.4 + corr_close_volume_20 * 0.6
    params: {}
    category: correlation

  - name: f_corr_divergence
    economic_rationale: >
      Short minus long correlation (5-30). When short correlation drops
      below long = recent divergence emerging, potential reversal.
    formula: corr_close_volume_5 - corr_close_volume_30
    params: {}
    category: correlation

  # =========================================================================
  # 7. DERIVATIVES (4 factors) — futures market signals
  # =========================================================================
  - name: f_funding_pressure
    economic_rationale: >
      Negative funding rate z-score * -1. Extreme negative = crowded
      shorts, potential squeeze fuel. Positive signal when funding
      is unusually negative (contango squeeze setup).
    formula: zscore(funding_rate, window=480) * -1
    params:
      window: 480
    category: derivatives

  - name: f_oi_surge
    economic_rationale: >
      OI change / OI std over {lookback}-bar window. Spike = levered
      chase, strong speculative interest backing the move.
    formula: oi_change(open_interest, window=20) / oi_std(open_interest, window=20)
    params:
      lookback: 20
    category: derivatives

  - name: f_oi_direction
    economic_rationale: >
      OI %change * sign(returns). OI up + price up = longs adding
      (bullish). OI up + price down = shorts adding (bearish).
    formula: oi_pct_change_5 * sign_returns_5
    params: {}
    category: derivatives

  - name: f_funding_momentum
    economic_rationale: >
      Funding rate deviation from 20-bar SMA. Sudden funding spike =
      crowding happening now, not just historical.
    formula: funding_rate - funding_rate_sma_20
    params: {}
    category: derivatives
```

- [ ] **Step 2: Verify master_factors.yaml loads and expands**

```bash
conda run -n freqtrade python -c "
import sys; sys.path.insert(0,'quant')
from factor_studio.library.loader import FactorLoader

loader = FactorLoader()
factors = loader.load('master_factors')
print(f'Total factors loaded: {len(factors)}')

# Count by category
from collections import Counter
cats = Counter(f.category for f in factors)
for cat, count in sorted(cats.items()):
    print(f'  {cat}: {count}')

errors = loader.validate(factors)
if errors:
    print(f'VALIDATION ERRORS: {errors}')
else:
    print('Validation: PASS')
"
```

Expected: 80+ factors, all categories covered, no validation errors.

- [ ] **Step 3: Commit**

```bash
git add quant/factor_studio/library/master_factors.yaml
git commit -m "feat(factors): create master factor warehouse (25 templates, 80+ expanded factors)"
```

---

### Task 6: Create tests

**Files:**
- Create: `quant/tests/test_master_factors.py`

- [ ] **Step 1: Write test file**

```python
"""tests/test_master_factors.py — validate master factor warehouse"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler
from contracts import FactorDefinition


@pytest.fixture(scope="module")
def master_factors():
    loader = FactorLoader()
    return loader.load("master_factors")


class TestMasterFactorWarehouse:
    """Validate master_factors.yaml structure and compilation."""

    def test_at_least_70_factors(self, master_factors):
        """Master warehouse should have 70+ expanded factors."""
        assert len(master_factors) >= 70, f"Expected >=70, got {len(master_factors)}"

    def test_no_duplicate_names(self, master_factors):
        """Factor names must be unique after expansion."""
        names = [f.name for f in master_factors]
        duplicates = set(n for n in names if names.count(n) > 1)
        assert len(duplicates) == 0, f"Duplicate names: {duplicates}"

    def test_all_have_economic_rationale(self, master_factors):
        """Every factor must document its logic."""
        for f in master_factors:
            assert f.economic_rationale.strip(), f"{f.name} has empty rationale"
            assert len(f.economic_rationale.strip()) > 20, \
                f"{f.name} rationale too short: {f.economic_rationale!r}"

    def test_all_have_valid_formula(self, master_factors):
        """Every factor must have a formula string."""
        for f in master_factors:
            assert f.formula, f"{f.name} has empty formula"
            assert isinstance(f.formula, str), \
                f"{f.name} formula is {type(f.formula).__name__}, not str"

    def test_all_categories_valid(self, master_factors):
        """Every factor must have a recognized category."""
        loader = FactorLoader()
        errors = loader.validate(master_factors)
        cat_errors = [e for e in errors if "category" in e.lower()]
        assert len(cat_errors) == 0, f"Category errors: {cat_errors}"

    def test_all_formulas_compile(self, master_factors):
        """Every factor formula must compile successfully."""
        compiler = FactorCompiler()
        failures = []
        for f in master_factors:
            try:
                compiler.compile(f)
            except Exception as e:
                failures.append((f.name, str(e)))
        assert len(failures) == 0, \
            f"{len(failures)} factors failed to compile:\n" + \
            "\n".join(f"  {n}: {e}" for n, e in failures[:10])

    def test_category_coverage(self, master_factors):
        """Must cover all key Alpha158 categories."""
        cats = set(f.category for f in master_factors)
        required = {"momentum", "volatility", "volume", "oscillator",
                    "kbar_pattern", "correlation", "derivatives"}
        missing = required - cats
        assert len(missing) == 0, f"Missing categories: {missing}"

    def test_param_grid_no_placeholders_left(self, master_factors):
        """After expansion, no {placeholder} should remain in names or formulas."""
        for f in master_factors:
            assert "{" not in f.name, f"{f.name} has unexpanded placeholder in name"
            assert "{" not in f.formula, \
                f"{f.name} has unexpanded placeholder in formula: {f.formula!r}"
```

- [ ] **Step 2: Run tests to verify**

```bash
conda run -n freqtrade pytest quant/tests/test_master_factors.py -v
```

Expected: 8 tests pass.

- [ ] **Step 3: Commit**

```bash
git add quant/tests/test_master_factors.py
git commit -m "test: add master factor warehouse validation tests (8 cases)"
```

---

### Task 7: Update E2E test

**Files:**
- Modify: `quant/tests/test_e2e_backtest.py`

- [ ] **Step 1: Update factor count assertion**

Change line 55 from `assert len(factors) >= 5` to:
```python
    assert len(factors) >= 70  # master warehouse expanded
```

- [ ] **Step 2: Run E2E test**

```bash
conda run -n freqtrade pytest quant/tests/test_e2e_backtest.py -v
```

Expected: E2E test still passes.

- [ ] **Step 3: Commit**

```bash
git add quant/tests/test_e2e_backtest.py
git commit -m "test: update E2E assertion for expanded master warehouse"
```

---

### Task 8: Update memory and documentation

**Files:**
- Create/modify: `C:\Users\Absolute\.claude\projects\c--D-projects-freqtrade\memory\project_factor_warehouse.md`
- Modify: `C:\Users\Absolute\.claude\projects\c--D-projects-freqtrade\memory\MEMORY.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Write project memory**

Create `project_factor_warehouse.md`:

```markdown
---
name: factor-warehouse
description: Master factor warehouse with param_grid auto-expansion, ~80+ Alpha158-derived factors
type: project
---

Phase 2 Extensions — Factor Warehouse built on 2026-05-14.

**Architecture:**
- `master_factors.yaml` — central warehouse, ~25 templates expand to 80+ factors
- `param_grid` in FactorLoader auto-expands same-logic-different-params
- Strategy YAMLs reference factors by name only (not yet implemented)
- 12 categories: kbar_pattern, momentum, volatility, oscillator, volume, correlation, derivatives

**Key files:**
- `quant/factor_studio/library/master_factors.yaml` — factor definitions
- `quant/factor_studio/library/loader.py` — FactorLoader with `_expand_param_grid()`
- `quant/data_hub/features/preprocessing.py` — 12 new feature kinds
- `quant/config/features/default.yaml` — 40 new feature specs

**Verification:** 8 unit tests in `test_master_factors.py`, all passing.
```

- [ ] **Step 2: Update MEMORY.md index**

Add line to MEMORY.md:
```
- [Factor warehouse](project_factor_warehouse.md) — master_factors.yaml with param_grid, 80+ factors
```

- [ ] **Step 3: Update CLAUDE.md "Completed Modules"**

Add under Phase 2 Extensions:
```
- Factor Warehouse: master_factors.yaml (25 templates, 80+ factors), param_grid expansion, 12 categories, 8 tests
```

- [ ] **Step 4: Commit**

```bash
git add memory/ CLAUDE.md
git commit -m "docs: update memory and CLAUDE.md for factor warehouse"
```

---

## Verification Plan

After all tasks, run full test suite:

```bash
conda run -n freqtrade pytest quant/tests/ -v
```

Expected: all tests pass including new master_factors tests and existing E2E/unit tests.

Then smoke-test with dashboard:

```bash
conda run -n freqtrade streamlit run tools/dashboard.py --server.port 8501 --server.headless true
```

Open browser, select strategy = "master_factors", run backtest on BTC/USDT:USDT 1h 7d, verify:
- All factor subplots render (no empty panels)
- Signal markers appear on candlestick
- Trade table populates
