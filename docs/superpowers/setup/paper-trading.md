# Paper Trading Setup

Paper trading runs the full signal pipeline against real-time data without placing real orders.

## Two processes to run (in separate terminals)

**Terminal 1 — Signal generator (every 15 min):**
```bash
conda activate freqtrade
python tools/paper_trader.py
```

**Terminal 2 — freqtrade dry_run (stays running):**
```bash
conda activate freqtrade
make paper-trade
```

## Single tick (for testing)
```bash
make paper-signals
make paper-report
```

## How it works

1. `paper_trader.py` fetches latest OHLCV + derivatives every 15 min
2. Runs walk-forward backtest with IC-weighted signal generation
3. Filters signals through RiskGate (fail-closed)
4. Writes `user_data/signals/signal.jsonl` + `signal.ready` (overwrite mode)
5. freqtrade's `SignalReceiver` strategy polls for the `.ready` flag and executes virtual trades
6. `paper_report.py` reads freqtrade's `tradesv3.dryrun.sqlite` and prints daily PnL

## Config

Edit `quant/config/paper_trading.yaml`:

| Key | Default | Description |
|-----|---------|-------------|
| symbol | BTC/USDT:USDT | Trading pair (perp) |
| timeframe | 15m | Candle interval |
| data_period | 25d | Lookback for factor warmup |
| train_window | 400 | Walk-forward train bars |
| test_window | 100 | Walk-forward test bars |
| min_strength | 0.2 | Signal strength threshold |
| tick_interval_seconds | 900 | Scheduler interval |

## Makefile targets

| Target | Description |
|--------|-------------|
| `make paper-signals` | Run one tick (fetch + signals) |
| `make paper-trade` | Start freqtrade dry_run |
| `make paper-report` | Print daily PnL report |
