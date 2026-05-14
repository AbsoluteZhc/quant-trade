# Session Changelog: Alpha158 Factor Warehouse

**Date:** 2026-05-14
**Plan:** `docs/superpowers/plans/2026-05-14-alpha158-factor-warehouse.md`

## Changes Summary

### New Files
- `quant/factor_studio/library/master_factors.yaml` — 81 factors, 7 categories, param_grid expansion
- `quant/tests/test_master_factors.py` — 8 validation tests

### Modified Files

**`quant/data_hub/features/preprocessing.py`**
- 12 new feature kinds: kmid, klen, kup, klow, ema, macd, bollinger, wr, bias, adx
- Multi-output support: macd/bollinger/adx return dicts, compute_features handles union
- Added high_col/low_col/close_col/open_col to source_keys check

**`quant/config/features/default.yaml`**
- 40 new feature specs (66 total columns)
- Categories: K-line patterns, trend (EMA/MACD/BIAS), Bollinger bands, oscillators (RSI6/24, WR), ADX, additional volatility/correlation windows, volume SMAs (5/10)

**`quant/factor_studio/library/loader.py`**
- `_expand_param_grid()` method — `{placeholder}` substitution, itertools.product
- `load()` updated to expand param_grid before creating FactorDefinitions
- New categories in validator: kbar_pattern, oscillator, correlation

**`quant/factor_studio/library/compiler.py`**
- `_SAFE_FUNCS` extended: `clip`, `log`

**`CLAUDE.md`**
- Added Factor Warehouse to Completed Modules
- Updated Next Module section

**Memory files:**
- Created `memory/project_factor_warehouse.md`
- Created `memory/MEMORY.md` (index)

### Not Changed
- `pump_coin_factors.yaml` / `spot_alt_factors.yaml` — strategy configs deferred
- `contracts.py` — FactorDefinition unchanged
- `signal/generator.py` — unchanged
- `backtest/walk_forward.py` — unchanged

### Bug Fixes (included from earlier in session)
- `market.py`: `_to_epoch_ms()` replaces `.timestamp()` (Windows CST timezone fix)
- `market.py`: `fetch_open_interest_history` — omit startTime, backward pagination (Binance -1130 fix)
- `tools/dashboard.py`: proxy from dev.yaml, datetime.utcnow() fix

## Test Results
- `test_master_factors.py`: 8/8 PASSED
- Full suite: new tests pass; 2 pre-existing network tests fail (dapi.binance.com timeout, unrelated)

## Server Sync Instructions
1. Pull latest code from master
2. The `master_factors.yaml` is self-contained — just pull and it works
3. New dependencies: none (all new kinds use only pandas/numpy)
4. Verify: `pytest quant/tests/test_master_factors.py -v`
