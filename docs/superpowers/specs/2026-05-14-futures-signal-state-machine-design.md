# Futures Signal State Machine Design

## Goal

Make `SignalGenerator` stateful so it produces proper futures signals (OPEN_LONG/CLOSE_LONG/OPEN_SHORT/CLOSE_SHORT) with reasonable holding periods, instead of stateless BUY/SELL on every bar.

## Problem Statement

Current `SignalGenerator` is stateless: each bar independently evaluates strength and emits BUY or SELL. This causes:

1. **1-bar holding periods**: Consecutive BUY signals get paired as "close previous, open new" by `pair_signals_to_trades`, resulting in every trade lasting exactly 1 bar.
2. **No short positions**: Negative strength outputs SELL (close-long semantics), never OPEN_SHORT.
3. **Excessive trading**: 976 raw signals in 25 days of 15m data — most are noise from threshold-crossing on every bar.

Evidence from 2026-05-14 backtest (BTC/USDT:USDT 1h, 14d):
- 49 trades, all LONG, all 1h duration
- Win rate ~50%, no alpha
- Consecutive BUY signals (02:00, 03:00, 04:00...) treated as independent positions

## Architecture

### State Machine (futures mode)

```
                    strength >= entry_threshold
         FLAT ─────────────────────────────────────→ LONG
          ↑ ↑                                         │
          │ │    strength < exit_threshold             │
          │ └─────────────────────────────────────────┘
          │
          │      strength <= -entry_threshold
          │←─────────────────────────────────────── SHORT
          │                                           ↑ ↑
          │      strength > -exit_threshold           │ │
          └───────────────────────────────────────────┘ │
                                                        │
         FLAT ──────────────────────────────────────────┘
                    strength <= -entry_threshold
```

Transitions that produce signals:

| From | Condition | Signals Emitted | To |
|------|-----------|-----------------|-----|
| FLAT | strength >= entry_threshold | OPEN_LONG | LONG |
| FLAT | strength <= -entry_threshold | OPEN_SHORT | SHORT |
| LONG | strength < exit_threshold | CLOSE_LONG | FLAT |
| LONG | strength <= -entry_threshold | CLOSE_LONG, OPEN_SHORT | SHORT |
| SHORT | strength > -exit_threshold | CLOSE_SHORT | FLAT |
| SHORT | strength >= entry_threshold | CLOSE_SHORT, OPEN_LONG | LONG |

### Spot mode (backward compatible)

Spot mode retains current stateless behavior:
- strength >= min_strength → BUY
- strength <= -min_strength → SELL

No state tracking, no changes to existing behavior.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| mode | "spot" | "spot" or "futures" |
| entry_threshold | 0.2 | Minimum abs(strength) to open a position |
| exit_threshold | 0.1 | Strength drops below this → close position |

The hysteresis band (entry=0.2, exit=0.1) prevents rapid open/close cycling when strength oscillates near the threshold.

## Components

### 1. SignalGenerator (modified)

File: `quant/factor_studio/signal/generator.py`

Changes:
- Add `mode` parameter ("spot" | "futures")
- Add `exit_threshold` parameter (default 0.1)
- Add internal `_position` state: "FLAT" | "LONG" | "SHORT"
- `generate()` in futures mode: evaluate state transitions, emit appropriate signals
- `generate()` in spot mode: unchanged behavior
- Add `reset()` method to clear state
- Add `state` property to read current position

Key design decisions:
- Generator instance is reused across calls (stateful)
- Reversal (LONG→SHORT) emits two signals in order: CLOSE first, then OPEN
- Position field: OPEN signals get position=1.0, CLOSE signals get position=0.0
- Strength on CLOSE signals: absolute value of current strength (not the entry strength)

### 2. WalkForwardBacktester (modified)

File: `quant/factor_studio/backtest/walk_forward.py`

Changes:
- Accept `mode` parameter, pass to SignalGenerator
- Create ONE SignalGenerator instance outside the window loop
- Reuse across all test windows (state persists across window boundaries)
- No more `gen = SignalGenerator(...)` inside the loop

This ensures a position opened in window N isn't artificially closed at the window boundary.

### 3. Config propagation

- `quant/config/paper_trading.yaml`: add `mode: futures`
- `tools/paper_trader.py`: pass `mode` from config to WalkForwardBacktester
- `tools/dashboard_backtest.py`: pass `mode` parameter (default "futures" for perp pairs, "spot" otherwise)

### 4. Downstream compatibility

These modules already handle futures signals correctly — no changes needed:
- `tools/dashboard_backtest.py` `pair_signals_to_trades()`: already recognizes OPEN_LONG/CLOSE_LONG/OPEN_SHORT/CLOSE_SHORT
- `quant/trading/strategies/signal_receiver.py`: already routes futures signals
- `quant/risk_gate/gate.py`: checks strength/cooldown regardless of signal type

## Signal ordering guarantee

When a reversal occurs (e.g., LONG→SHORT), two signals are emitted for the same timestamp. The CLOSE signal MUST appear before the OPEN signal in the output list. This ensures:
1. `pair_signals_to_trades` correctly closes the existing trade before opening a new one
2. freqtrade's SignalReceiver processes them in order from the JSONL file

## Testing Strategy

1. **Unit tests for state machine transitions**: Test each of the 6 transitions in isolation
2. **Spot mode regression**: Verify spot mode output is identical to current behavior
3. **Cross-window state persistence**: Verify position state survives window boundaries in walk-forward
4. **Reversal signal ordering**: Verify CLOSE appears before OPEN on same timestamp
5. **Integration**: Run walk-forward on synthetic data in futures mode, verify trades have >1 bar duration and include SHORT trades

## Expected Impact

After implementation:
- Trade count drops significantly (no more 1-bar trades from consecutive same-direction signals)
- Holding periods determined by signal strength dynamics (hours to days)
- SHORT trades appear when factors turn bearish
- Dashboard backtest and paper trader automatically benefit (same walk-forward pipeline)
