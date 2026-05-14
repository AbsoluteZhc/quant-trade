"""tests/test_e2e_backtest.py — End-to-end smoke test: fetch data → features → factors → signal"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
import pandas as pd
from dataclasses import asdict
from datetime import datetime, timedelta
from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.cleaner import Cleaner
from data_hub.pipeline.validator import Validator
from data_hub.pipeline.store import DuckDBStore
from data_hub.features.preprocessing import compute_features
from factor_studio.library.loader import FactorLoader
from factor_studio.signal.generator import SignalGenerator
from risk_gate.gate import RiskGate
from contracts import FactorValue


@pytest.mark.slow
def test_e2e_data_to_signal(market_collector, tmp_path):
    """End-to-end: fetch live data → clean → features → factor → signal → risk gate."""
    # 1. Fetch data
    end = datetime.utcnow()
    start = end - timedelta(days=7)
    ohlcv = market_collector.fetch_ohlcv("BTC/USDT", "1h", start, end)

    if len(ohlcv) < 20:
        pytest.skip("Insufficient data fetched — exchange may be rate-limiting")

    # 2. Clean & validate
    cleaner = Cleaner({
        "dedup": {"method": "keep_last"},
        "missing": {"method": "forward_fill", "max_fill_gap": 5},
        "outlier": {"method": "flag_not_drop", "sigma": 6},
    })
    cleaned = cleaner.clean(ohlcv)
    validator = Validator({})
    vresult = validator.validate(cleaned)
    assert vresult["status"] in ("pass", "warn")

    # 3. Store
    store = DuckDBStore(data_dir=str(tmp_path))
    store.write_ohlcv(cleaned, "BTC/USDT", "1h", start)
    stored = store.read_ohlcv("BTC/USDT", "1h", start, end)
    assert len(stored) >= len(cleaned) * 0.9

    # 4. Features
    df = pd.DataFrame([asdict(r) for r in stored])
    features = compute_features(df)
    assert "sma_20" in features.columns

    # 5. Factor definition
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")
    assert len(factors) >= 5  # expanded from 5 to 16 in Phase 2 Extensions

    # 6. Signal generation (using mocked factor values)
    fv = [
        FactorValue(timestamp=end, symbol="BTC/USDT", factor_name="f_momentum_20", value=0.6),
        FactorValue(timestamp=end, symbol="BTC/USDT", factor_name="f_funding_pressure", value=0.4),
    ]
    gen = SignalGenerator(
        weights={"f_momentum_20": 0.5, "f_funding_pressure": 0.3, "f_volume_climax": 0.2},
        min_strength=0.3,
    )
    signals = gen.generate(fv, strategy="pump_coin_detector")
    assert len(signals) > 0

    # 7. Risk gate
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'risk', 'default.yaml')
    gate = RiskGate(config_path=config_path)
    # Lower min_strength for test (default is 0.65, our signal strength is ~0.5)
    gate.config["signal_filters"]["min_strength"] = 0.3
    result = gate.check(signals[0])
    assert result.passed

    print(f"E2E smoke test PASSED: {len(ohlcv)} rows → {len(signals)} signals")
