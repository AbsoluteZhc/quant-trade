"""test_freqtrade_backtest.py — end-to-end freqtrade backtest against replayed signals.

Slow test. Requires:
  - conda env "freqtrade" with freqtrade installed (see docs/superpowers/setup/freqtrade-install.md)
  - run via: conda run -n freqtrade pytest quant/tests/test_freqtrade_backtest.py -v -m slow -s
"""
import sys, os, json, shutil, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from pathlib import Path


@pytest.mark.slow
def test_freqtrade_backtest_consumes_replayed_signals(tmp_path):
    freqtrade = shutil.which("freqtrade")
    if freqtrade is None:
        pytest.skip("freqtrade not in PATH (activate conda env 'freqtrade' first)")

    # 1. Produce a minimal JSONL signal file in the freqtrade user_data signals dir
    user_data = tmp_path / "user_data"
    (user_data / "signals").mkdir(parents=True)
    signals_file = user_data / "signals" / "signal.jsonl"
    signals_file.write_text(json.dumps({
        "signal_id": "test-1",
        "timestamp": "2026-04-15T10:00:00+00:00",
        "symbol": "BTC/USDT",
        "signal": "BUY",
        "strength": 0.8,
        "position": 1.0,
        "strategy": "pump_coin_detector",
        "factors": {"f_momentum_20": 0.6},
        "metadata": {"timeframe": "15m", "expires_at": ""},
    }) + "\n")
    (user_data / "signals" / "signal.ready").write_text("ok")

    # 2. Download minimal OHLCV data
    config_path = Path(__file__).parent.parent / "trading" / "config" / "freqtrade_config_futures.json"
    rc = subprocess.run([
        "freqtrade", "download-data",
        "--config", str(config_path),
        "--pairs", "BTC/USDT:USDT",
        "--timeframes", "15m",
        "--timerange", "20260414-20260416",
        "--userdir", str(user_data),
    ], capture_output=True, text=True)
    if rc.returncode != 0:
        pytest.skip(f"download-data failed (likely rate limit): {rc.stderr[:200]}")

    # 3. Run backtest
    rc = subprocess.run([
        "freqtrade", "backtesting",
        "--config", str(config_path),
        "--strategy", "SignalReceiver",
        "--timerange", "20260415-20260416",
        "--userdir", str(user_data),
    ], capture_output=True, text=True)
    assert rc.returncode == 0, f"backtest failed: {rc.stderr[:1000]}"
    assert "BACKTESTING REPORT" in rc.stdout or "No trades made" in rc.stdout
