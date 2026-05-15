# Paper Trading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the full signal pipeline (data → features → factors → signals → risk gate → freqtrade dry_run) on a recurring schedule, producing a daily PnL report without real money.

**Architecture:** A scheduler script (`tools/paper_trader.py`) runs every N minutes via a simple loop (or cron). Each tick: fetch latest candles, compute features, run walk-forward on a rolling window, write signals to `user_data/signals/`, then invoke `freqtrade trade --dry-run` as a subprocess. A separate `tools/paper_report.py` reads freqtrade's dry-run trade log and prints a daily summary. No new infrastructure — reuses all existing modules.

**Tech Stack:** Python scheduler (APScheduler or simple `time.sleep` loop), existing `quant/` modules, freqtrade 2026.4 dry_run mode (conda env `freqtrade`), pandas.

---

## Key Design Decisions

- **Scheduler**: `APScheduler` (pip install apscheduler) for clean interval scheduling. Falls back to `time.sleep` loop if APScheduler unavailable.
- **freqtrade mode**: `freqtrade trade --dry-run` (not backtesting). This runs the live trading loop against real-time data but never places real orders.
- **Signal update frequency**: every 15 minutes (matches the 15m timeframe). Each tick regenerates signals for the latest rolling window.
- **Walk-forward window**: train=400 bars (≈4 days of 15m), test=100 bars (≈1 day). On each tick, only the most recent test window matters — signals for past bars are already consumed.
- **Report**: daily summary at 08:00 CST — yesterday's virtual trades, PnL, win rate.
- **freqtrade config**: uses `freqtrade_config_futures.json` (BTC/USDT:USDT perp). Spot config also supported via `--config` flag.

---

## File Structure

```
tools/
├── paper_trader.py           # Create: Task 1-3 — scheduler + signal loop
├── paper_report.py           # Create: Task 4 — daily PnL report
quant/
├── config/
│   └── paper_trading.yaml    # Create: Task 1 — paper trading params
```

---

### Task 1: Paper trading config + signal generation loop

**Files:**
- Create: `quant/config/paper_trading.yaml`
- Create: `tools/paper_trader.py` (signal generation part only)

- [ ] **Step 1: Create `quant/config/paper_trading.yaml`**

```yaml
# Paper trading parameters
symbol: BTC/USDT:USDT
timeframe: 15m
exchange: binance
data_period: 25d          # must cover factor warmup (f_funding_pressure needs 7.5d)
train_window: 400         # bars
test_window: 100          # bars
min_strength: 0.2
strategy: pump_coin_detector
tick_interval_seconds: 900   # 15 minutes
freqtrade_config: quant/trading/config/freqtrade_config_futures.json
signals_dir: user_data/signals
```

- [ ] **Step 2: Create `tools/paper_trader.py` with signal generation function**

```python
#!/usr/bin/env python3
"""
tools/paper_trader.py — Paper trading scheduler

Run: python tools/paper_trader.py
     python tools/paper_trader.py --once   # single tick, then exit
     python tools/paper_trader.py --config quant/config/paper_trading.yaml

Each tick:
  1. Fetch latest OHLCV + derivatives
  2. Compute features + factors
  3. Walk-forward → signals
  4. Write signals to user_data/signals/signal.jsonl
  5. freqtrade trade --dry-run picks them up automatically
"""
import sys
import os
import json
import time
import argparse
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))

import numpy as np
import pandas as pd
import yaml

from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.cleaner import Cleaner
from data_hub.features.preprocessing import compute_features
from factor_studio.library.loader import FactorLoader
from factor_studio.library.compiler import FactorCompiler
from factor_studio.backtest.walk_forward import WalkForwardBacktester
from risk_gate.gate import RiskGate


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def fetch_frame(cfg: dict) -> pd.DataFrame:
    """Fetch OHLCV + derivatives, compute features, return unified DataFrame."""
    c = MarketCollector(exchange=cfg["exchange"])
    period_days = int(cfg["data_period"].rstrip("d"))
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - timedelta(days=period_days)

    rows = c.fetch_ohlcv(cfg["symbol"], cfg["timeframe"], start, end)
    if not rows:
        raise RuntimeError(f"No OHLCV data returned for {cfg['symbol']}")

    cleaner = Cleaner({"dedup": {"method": "keep_last"},
                        "missing": {"method": "forward_fill", "max_fill_gap": 5},
                        "outlier": {"method": "flag_not_drop", "sigma": 6}})
    cleaned = cleaner.clean(rows)
    df = pd.DataFrame([asdict(r) for r in cleaned])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Derivatives
    try:
        fr_rows = c.fetch_funding_rate_history(cfg["symbol"], start, end)
        fr_df = pd.DataFrame([asdict(r) for r in fr_rows])[["timestamp", "funding_rate"]]
        fr_df["timestamp"] = pd.to_datetime(fr_df["timestamp"])
        fr_df = fr_df.set_index("timestamp").sort_index()
        ts_idx = pd.DatetimeIndex(df["timestamp"])
        df["funding_rate"] = (fr_df.reindex(ts_idx.union(fr_df.index))
                               .sort_index().ffill().reindex(ts_idx)["funding_rate"]
                               .fillna(0).values)
    except Exception as e:
        print(f"  WARNING: funding rate failed ({e}), using 0")
        df["funding_rate"] = 0.0

    try:
        oi_rows = c.fetch_open_interest_history(cfg["symbol"], cfg["timeframe"], start, end)
        oi_df = pd.DataFrame([asdict(r) for r in oi_rows])[["timestamp", "open_interest"]]
        oi_df["timestamp"] = pd.to_datetime(oi_df["timestamp"])
        oi_df = oi_df.set_index("timestamp").sort_index()
        ts_idx = pd.DatetimeIndex(df["timestamp"])
        df["open_interest"] = (oi_df.reindex(ts_idx.union(oi_df.index))
                                .sort_index().ffill().reindex(ts_idx)["open_interest"]
                                .fillna(0).values)
    except Exception as e:
        print(f"  WARNING: OI failed ({e}), using 0")
        df["open_interest"] = 0.0

    return compute_features(df)


def generate_signals(df: pd.DataFrame, cfg: dict) -> list:
    """Run walk-forward on df, filter through risk gate, return passing signals."""
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")
    compiler = FactorCompiler()

    usable = []
    for fd in factors:
        try:
            fn = compiler.compile(fd)
            vals = fn(df)
            if sum(1 for v in vals if not np.isnan(v.value)) > 10:
                usable.append(fd)
        except Exception:
            continue

    if not usable:
        return []

    wf = WalkForwardBacktester(
        train_window=cfg["train_window"],
        test_window=cfg["test_window"],
        step=cfg["test_window"],
        min_strength=cfg["min_strength"],
        strategy=cfg["strategy"],
        timeframe=cfg["timeframe"],
    )
    raw_signals = wf.run(df, usable)

    # Risk gate filter
    risk_config = os.path.join(os.path.dirname(__file__), '..', 'quant', 'config', 'risk', 'default.yaml')
    gate = RiskGate(config_path=risk_config)
    passed = [s for s in raw_signals if gate.check(s).passed]
    return passed


def write_signals(signals: list, cfg: dict) -> Path:
    """Overwrite signal.jsonl + signal.ready for freqtrade to consume."""
    sig_dir = Path(cfg["signals_dir"])
    sig_dir.mkdir(parents=True, exist_ok=True)
    sig_file = sig_dir / "signal.jsonl"
    ready_file = sig_dir / "signal.ready"

    # Remove stale ready flag first
    ready_file.unlink(missing_ok=True)

    with open(sig_file, "w") as f:
        for s in signals:
            f.write(json.dumps(s.to_json(), default=str) + "\n")

    ready_file.write_text("ok")
    return sig_file


def tick(cfg: dict) -> None:
    """One paper trading tick."""
    now_cst = datetime.now(timezone.utc).astimezone(
        __import__("zoneinfo", fromlist=["ZoneInfo"]).ZoneInfo("Asia/Shanghai")
    )
    print(f"\n[{now_cst.strftime('%Y-%m-%d %H:%M:%S')} CST] tick start")

    try:
        print("  fetching data...")
        df = fetch_frame(cfg)
        print(f"  {len(df)} bars loaded")

        print("  generating signals...")
        signals = generate_signals(df, cfg)
        print(f"  {len(signals)} signals passed risk gate")

        sig_file = write_signals(signals, cfg)
        buy_n = sum(1 for s in signals if s.signal in ("BUY", "OPEN_LONG"))
        sell_n = len(signals) - buy_n
        print(f"  written to {sig_file}  (BUY={buy_n} SELL/SHORT={sell_n})")

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Paper trading scheduler")
    parser.add_argument("--config", default="quant/config/paper_trading.yaml")
    parser.add_argument("--once", action="store_true", help="Run one tick then exit")
    args = parser.parse_args()

    cfg = load_config(args.config)
    interval = cfg.get("tick_interval_seconds", 900)

    print(f"Paper trader starting — {cfg['symbol']} {cfg['timeframe']}")
    print(f"Tick interval: {interval}s  |  Config: {args.config}")
    print("freqtrade dry_run must be running separately:")
    print(f"  conda run -n freqtrade freqtrade trade --dry-run --config {cfg['freqtrade_config']}")
    print()

    if args.once:
        tick(cfg)
        return

    while True:
        tick(cfg)
        print(f"  sleeping {interval}s until next tick...")
        time.sleep(interval)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify single tick runs**

Run: `python tools/paper_trader.py --once`
Expected:
```
Paper trader starting — BTC/USDT:USDT 15m
...
[2026-05-13 21:xx:xx CST] tick start
  fetching data...
  2432 bars loaded
  generating signals...
  N signals passed risk gate
  written to user_data/signals/signal.jsonl
```

---

### Task 2: freqtrade dry_run integration test

**Files:**
- Create: `quant/tests/test_paper_trader.py`

- [ ] **Step 1: Write the test**

Create `quant/tests/test_paper_trader.py`:
```python
"""test_paper_trader.py — verify paper trader tick produces valid signal file."""
import sys, os, json, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import asdict
from contracts import OHLCVRow, DerivativesRow


def _make_synth_df(n=1200) -> pd.DataFrame:
    """Synthetic OHLCV + derivatives frame, no network needed."""
    rng = np.random.default_rng(42)
    base = datetime(2026, 4, 1)
    close = 90000 + np.cumsum(rng.standard_normal(n) * 100)
    df = pd.DataFrame({
        "timestamp": [base + timedelta(minutes=15 * i) for i in range(n)],
        "symbol": ["BTC/USDT:USDT"] * n,
        "exchange": ["binance"] * n,
        "timeframe": ["15m"] * n,
        "open": close - 50,
        "high": close + 100,
        "low": close - 100,
        "close": close,
        "volume": rng.integers(100, 500, n).astype(float),
        "funding_rate": rng.standard_normal(n) * 0.0005,
        "open_interest": rng.integers(80000, 120000, n).astype(float),
    })
    # Pre-compute features needed by factors
    from data_hub.features.preprocessing import compute_features
    return compute_features(df)


def test_generate_signals_returns_list(tmp_path):
    """generate_signals produces a list (may be empty for short data)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools'))
    from paper_trader import generate_signals
    df = _make_synth_df(n=1200)
    cfg = {
        "train_window": 400, "test_window": 100,
        "min_strength": 0.05, "strategy": "pump_coin_detector",
        "timeframe": "15m",
    }
    signals = generate_signals(df, cfg)
    assert isinstance(signals, list)


def test_write_signals_creates_jsonl_and_ready(tmp_path):
    """write_signals creates signal.jsonl + signal.ready."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools'))
    from paper_trader import generate_signals, write_signals
    from contracts import Signal
    from datetime import timezone

    signals = [Signal(
        timestamp=datetime(2026, 5, 1, tzinfo=timezone.utc),
        symbol="BTC/USDT:USDT", signal="BUY",
        strength=0.7, position=1.0, strategy="pump_coin_detector",
    )]
    cfg = {"signals_dir": str(tmp_path)}
    sig_file = write_signals(signals, cfg)

    assert sig_file.exists()
    assert (tmp_path / "signal.ready").exists()
    lines = sig_file.read_text().splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert obj["signal"] == "BUY"
    assert "signal_id" in obj


def test_write_signals_overwrites_stale(tmp_path):
    """Each tick overwrites the previous signal file."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools'))
    from paper_trader import write_signals
    from contracts import Signal
    from datetime import timezone

    cfg = {"signals_dir": str(tmp_path)}
    s1 = [Signal(timestamp=datetime(2026, 5, 1, tzinfo=timezone.utc),
                  symbol="BTC/USDT:USDT", signal="BUY", strength=0.7,
                  position=1.0, strategy="s")]
    s2 = [Signal(timestamp=datetime(2026, 5, 1, tzinfo=timezone.utc),
                  symbol="BTC/USDT:USDT", signal="SELL", strength=0.6,
                  position=0.0, strategy="s")]
    write_signals(s1, cfg)
    write_signals(s2, cfg)

    lines = (tmp_path / "signal.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["signal"] == "SELL"
```

- [ ] **Step 2: Run tests**

Run: `PYTHONPATH=quant pytest quant/tests/test_paper_trader.py -v`
Expected: 3 pass.

- [ ] **Step 3: Commit**

```bash
git add quant/config/paper_trading.yaml tools/paper_trader.py quant/tests/test_paper_trader.py
git commit -m "feat(paper-trading): scheduler + signal loop + tests"
```

---

### Task 3: freqtrade dry_run launch helper + Makefile target

**Files:**
- Modify: `Makefile` — add `paper` target
- Create: `docs/superpowers/setup/paper-trading.md`

- [ ] **Step 1: Add `paper` target to Makefile**

In `Makefile`, add after the `test-freqtrade` target:
```makefile
paper-signals:
	python tools/paper_trader.py --once

paper-trade:
	conda run -n freqtrade freqtrade trade \
		--dry-run \
		--config quant/trading/config/freqtrade_config_futures.json \
		--strategy SignalReceiver

paper-report:
	python tools/paper_report.py
```

- [ ] **Step 2: Create setup doc**

Create `docs/superpowers/setup/paper-trading.md`:
```markdown
# Paper Trading Setup

Paper trading runs the full signal pipeline against real-time data without placing real orders.

## Two processes to run (in separate terminals)

**Terminal 1 — Signal generator (every 15 min):**
```bash
python tools/paper_trader.py
```

**Terminal 2 — freqtrade dry_run (stays running):**
```bash
conda activate freqtrade
make paper-trade
```

## Single tick (for testing)
```bash
python tools/paper_trader.py --once
make paper-report
```

## How it works

1. `paper_trader.py` fetches latest data every 15 min
2. Runs walk-forward → signals → risk gate
3. Writes `user_data/signals/signal.jsonl`
4. freqtrade's `SignalReceiver` polls for the `.ready` flag and executes virtual trades
5. `paper_report.py` reads freqtrade's trade log and prints daily PnL

## Config

Edit `quant/config/paper_trading.yaml` to change symbol, timeframe, windows, etc.
```

- [ ] **Step 3: Verify Makefile targets**

Run: `make paper-signals`
Expected: one tick runs, signal file written.

- [ ] **Step 4: Commit**

```bash
git add Makefile docs/superpowers/setup/paper-trading.md
git commit -m "feat(paper-trading): Makefile targets + setup doc"
```

---

### Task 4: Daily PnL report

**Files:**
- Create: `tools/paper_report.py`

- [ ] **Step 1: Create `tools/paper_report.py`**

```python
#!/usr/bin/env python3
"""
tools/paper_report.py — Daily paper trading PnL report

Reads freqtrade's dry_run trade log from user_data/tradesv3.dryrun.sqlite
and prints a summary of yesterday's virtual trades.

Run: python tools/paper_report.py
     python tools/paper_report.py --days 7   # last 7 days
"""
import sys
import os
import argparse
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

CST = ZoneInfo("Asia/Shanghai")


def find_dryrun_db() -> Path | None:
    candidates = [
        Path("user_data/tradesv3.dryrun.sqlite"),
        Path("user_data/tradesv3.sqlite"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_trades(db_path: Path, since_days: int = 1) -> list[dict]:
    """Load closed trades from freqtrade's SQLite trade log."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cutoff = (datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat()
    rows = conn.execute("""
        SELECT pair, open_date, close_date, open_rate, close_rate,
               profit_abs, profit_ratio, stake_amount, is_open,
               enter_tag, exit_reason
        FROM trades
        WHERE close_date >= ? AND is_open = 0
        ORDER BY close_date DESC
    """, (cutoff,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def print_report(trades: list[dict], since_days: int) -> None:
    sep = "=" * 60
    now_cst = datetime.now(CST)
    print(f"\n{sep}")
    print(f"  Paper Trading Report — 最近 {since_days} 天")
    print(f"  生成时间: {now_cst.strftime('%Y-%m-%d %H:%M:%S')} CST")
    print(sep)

    if not trades:
        print("  暂无已平仓交易记录。")
        print(f"  数据库路径: {find_dryrun_db()}")
        print(sep)
        return

    total_pnl = sum(t["profit_abs"] for t in trades)
    win_trades = [t for t in trades if t["profit_abs"] > 0]
    loss_trades = [t for t in trades if t["profit_abs"] <= 0]
    win_rate = len(win_trades) / len(trades) * 100 if trades else 0

    print(f"  交易总数:  {len(trades)}")
    print(f"  胜率:      {win_rate:.1f}%  ({len(win_trades)}胜 / {len(loss_trades)}负)")
    print(f"  总虚拟PnL: {total_pnl:+.4f} USDT")
    if win_trades:
        avg_win = sum(t["profit_abs"] for t in win_trades) / len(win_trades)
        print(f"  平均盈利:  {avg_win:+.4f} USDT")
    if loss_trades:
        avg_loss = sum(t["profit_abs"] for t in loss_trades) / len(loss_trades)
        print(f"  平均亏损:  {avg_loss:+.4f} USDT")

    print(f"\n  最近 5 笔交易:")
    print(f"  {'交易对':<16} {'方向':<6} {'开仓价':>10} {'平仓价':>10} {'PnL':>10}  平仓原因")
    print(f"  {'-'*16} {'-'*6} {'-'*10} {'-'*10} {'-'*10}  {'-'*12}")
    for t in trades[:5]:
        direction = "LONG" if t.get("enter_tag", "") != "short" else "SHORT"
        close_dt = datetime.fromisoformat(t["close_date"].replace("Z", "+00:00"))
        close_cst = close_dt.astimezone(CST).strftime("%m-%d %H:%M")
        print(f"  {t['pair']:<16} {direction:<6} {t['open_rate']:>10.2f} "
              f"{t['close_rate']:>10.2f} {t['profit_abs']:>+10.4f}  "
              f"{t.get('exit_reason', '')}")

    print(sep)


def main():
    parser = argparse.ArgumentParser(description="Paper trading daily report")
    parser.add_argument("--days", type=int, default=1, help="Report last N days")
    args = parser.parse_args()

    db = find_dryrun_db()
    if db is None:
        print("ERROR: freqtrade dry_run database not found.")
        print("Make sure freqtrade has been running with --dry-run.")
        print("Expected: user_data/tradesv3.dryrun.sqlite")
        sys.exit(1)

    print(f"Reading from: {db}")
    trades = load_trades(db, since_days=args.days)
    print_report(trades, since_days=args.days)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify it runs (even with empty DB)**

Run: `python tools/paper_report.py`
Expected: either prints "暂无已平仓交易记录" (if no dry_run trades yet) or shows trade table. No crash.

- [ ] **Step 3: Commit**

```bash
git add tools/paper_report.py
git commit -m "feat(paper-trading): daily PnL report from freqtrade dry_run DB"
```

---

## Self-Review

**Spec coverage:**
- Every 15 min fetch + compute + signal ✓ (paper_trader.py tick loop)
- Risk gate filter ✓ (generate_signals calls RiskGate)
- freqtrade dry_run integration ✓ (writes signal.jsonl, freqtrade consumes)
- Daily PnL report ✓ (paper_report.py reads SQLite)
- CST timestamps ✓ (tick log + report both use Asia/Shanghai)
- Makefile targets ✓ (paper-signals, paper-trade, paper-report)
- Setup doc ✓

**Placeholder scan:** None found.

**Type consistency:**
- `generate_signals(df, cfg)` returns `list[Signal]` — used in `tick()` and test ✓
- `write_signals(signals, cfg)` returns `Path` — used in `tick()` and test ✓
- `load_trades(db, since_days)` returns `list[dict]` — used in `main()` ✓
