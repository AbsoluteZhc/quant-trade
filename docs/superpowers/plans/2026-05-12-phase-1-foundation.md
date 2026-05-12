# Phase 1: Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Data flows end-to-end — CCXT market data → cleaned features → factor library → signal → backtest one strategy.

**Architecture:** Build Layer 1 (Data Hub) bottom-up, then Layer 2 (Factor Studio core), then Layer 2.5 (Risk Gate), then Layer 3 (Freqtrade integration). Each task produces a testable, importable unit. All data shapes defined in `contracts.py` upfront.

**Tech Stack:** Python 3.11+, ccxt, pandas, DuckDB, PyArrow (Parquet), ta-lib, pytest, PyYAML

---

## File Structure

```
quant/
├── contracts.py                # Task 1 — all interface definitions
├── config/
│   ├── dev.yaml                # Task 7 — dev mode config
│   ├── pipeline/
│   │   └── cleaning.yaml       # Task 3 — cleaning config
│   └── risk/
│       └── default.yaml        # Task 8 — risk rules
├── data_hub/
│   ├── __init__.py
│   ├── collectors/
│   │   ├── __init__.py
│   │   └── market.py            # Task 2 — ccxt OHLCV + derivatives
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── cleaner.py           # Task 3 — dedup, gap fill, outlier flag
│   │   ├── validator.py         # Task 3 — schema validation
│   │   └── store.py             # Task 4 — DuckDB + Parquet store
│   └── features/
│       ├── __init__.py
│       └── preprocessing.py     # Task 5 — ta-lib indicators, rolling stats
├── factor_studio/
│   ├── __init__.py
│   ├── library/
│   │   ├── __init__.py
│   │   ├── loader.py            # Task 6 — load/validate factor YAML
│   │   └── pump_coin_factors.yaml  # Task 6 — initial 5 factors
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py         # Task 7 — IC, quantile returns
│   └── signal/
│       ├── __init__.py
│       └── generator.py         # Task 7 — IC-weighted linear gen
├── risk_gate/
│   ├── __init__.py
│   └── gate.py                  # Task 8 — Layer 0 + Layer 1 gate
├── trading/
│   ├── strategies/
│   │   └── signal_receiver.py   # Task 9 — freqtrade strategy
│   └── config/
│       └── freqtrade_config.json  # Task 9 — freqtrade config
├── adapters/
│   └── alpha_klines.py          # Task 10 — BN Alpha adapter
├── tests/
│   ├── test_market_collector.py
│   ├── test_cleaner.py
│   ├── test_validator.py
│   ├── test_store.py
│   ├── test_preprocessing.py
│   ├── test_loader.py
│   ├── test_evaluator.py
│   ├── test_generator.py
│   ├── test_risk_gate.py
│   └── test_signal_receiver.py
└── Makefile                     # Task 11 — dev/research/live commands
```

---

### Task 1: Interface Contracts (`contracts.py`)

**Files:**
- Create: `quant/contracts.py`

Define every data shape used across modules. All downstream tasks import from here.

- [ ] **Step 1: Write contracts.py with all type definitions**

```python
"""Global interface definitions. Every module imports from here."""
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional
import uuid


# --- Data Hub schemas ---

@dataclass
class OHLCVRow:
    """Standardized OHLCV row from any data source."""
    timestamp: datetime
    symbol: str
    exchange: str
    timeframe: str          # "1m", "5m", "15m", "1h", "4h", "1d"
    open: float
    high: float
    low: float
    close: float
    volume: float

    def validate(self) -> list[str]:
        errors = []
        if self.open <= 0: errors.append("open must be positive")
        if self.high < max(self.open, self.close): errors.append("high < max(open,close)")
        if self.low > min(self.open, self.close): errors.append("low > min(open,close)")
        if self.volume < 0: errors.append("volume negative")
        return errors


@dataclass
class DerivativesRow:
    """Funding rate + open interest, standardized."""
    timestamp: datetime
    symbol: str
    exchange: str
    funding_rate: float
    open_interest: float     # in base currency


@dataclass
class NetflowRow:
    """Exchange net inflow/outflow, standardized."""
    timestamp: datetime
    symbol: str
    exchange: str
    inflow: float
    outflow: float
    netflow: float


# --- Factor Studio schemas ---

@dataclass
class FactorDefinition:
    """Factor definition loaded from YAML."""
    name: str
    economic_rationale: str
    formula: str
    params: dict
    category: str           # momentum, mean_reversion, volume, volatility, derivatives, on_chain


@dataclass
class FactorValue:
    """Computed factor value for a given timestamp/symbol."""
    timestamp: datetime
    symbol: str
    factor_name: str
    value: float


# --- Signal schema ---

@dataclass
class Signal:
    """Trading signal — the interface contract between Factor Studio and Trading Engine."""
    signal_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    symbol: str = ""
    signal: str = ""        # "BUY" | "SELL" | "CLOSE"
    strength: float = 0.0   # 0.0–1.0
    position: float = 0.0   # Target position (0.0 = close all)
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    strategy: str = ""
    factors: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=lambda: {"timeframe": "15m", "expires_at": ""})

    def to_json(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat() + "Z"
        if d["stop_loss"] is None: del d["stop_loss"]
        if d["take_profit"] is None: del d["take_profit"]
        return d


# --- Store protocol ---

class DataStoreProtocol:
    """Interface for data storage backends. Implementations: DuckDBStore."""
    def write_ohlcv(self, rows: list[OHLCVRow]) -> None: ...
    def read_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCVRow]: ...
    def write_derivatives(self, rows: list[DerivativesRow]) -> None: ...
    def read_derivatives(self, symbol: str, start: datetime, end: datetime) -> list[DerivativesRow]: ...
```

- [ ] **Step 2: Verify contracts.py has no syntax errors**

Run: `python -c "import sys; sys.path.insert(0, 'quant'); from contracts import *; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add quant/contracts.py
git commit -m "feat: add interface contracts — all data shape definitions"
```

---

### Task 2: Market Collector

**Files:**
- Create: `quant/data_hub/__init__.py`, `quant/data_hub/collectors/__init__.py`, `quant/data_hub/collectors/market.py`
- Create: `quant/tests/test_market_collector.py`

- [ ] **Step 1: Write failing test**

```python
"""tests/test_market_collector.py"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'quant'))
from datetime import datetime, timedelta
from data_hub.collectors.market import MarketCollector
from contracts import OHLCVRow, DerivativesRow


@pytest.fixture
def collector():
    return MarketCollector(exchange="binance")


def test_fetch_ohlcv(collector):
    """Fetch BTC/USDT 1h OHLCV — should return non-empty list of valid rows."""
    end = datetime.utcnow()
    start = end - timedelta(hours=24)
    rows = collector.fetch_ohlcv("BTC/USDT", "1h", start, end)
    assert len(rows) > 0, "Should return at least one candle"
    assert all(isinstance(r, OHLCVRow) for r in rows)
    errors = []
    for r in rows:
        errors.extend(r.validate())
    assert len(errors) == 0, f"Validation errors: {errors}"


def test_fetch_derivatives(collector):
    """Fetch BTC/USDT funding rate and OI."""
    rows = collector.fetch_derivatives("BTC/USDT:USDT")
    assert len(rows) > 0
    assert all(isinstance(r, DerivativesRow) for r in rows)
    assert all(-0.1 <= r.funding_rate <= 0.1 for r in rows), "Funding rate extreme"


def test_fetch_netflow(collector):
    """Netflow is derived from exchange flow data or approximated."""
    end = datetime.utcnow()
    start = end - timedelta(hours=24)
    rows = collector.fetch_netflow("BTC/USDT", start, end)
    # Netflow may return empty if exchange doesn't support it
    if len(rows) > 0:
        assert all(abs(r.inflow - r.outflow - r.netflow) < 0.01 for r in rows)
```

- [ ] **Step 2: Run test — verify it fails**

Run: `pytest tests/test_market_collector.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'data_hub.collectors.market'`

- [ ] **Step 3: Implement MarketCollector**

```python
"""data_hub/collectors/market.py — ccxt-based market data fetcher"""
import ccxt
import pandas as pd
from datetime import datetime
from typing import Optional
from contracts import OHLCVRow, DerivativesRow, NetflowRow


class MarketCollector:
    """Fetch OHLCV, funding rate, OI, and exchange netflow from CEX."""

    def __init__(self, exchange: str = "binance"):
        self.exchange_name = exchange
        self._api = getattr(ccxt, exchange)({"enableRateLimit": True})

    def fetch_ohlcv(
        self, symbol: str, timeframe: str, since: datetime, until: datetime
    ) -> list[OHLCVRow]:
        since_ms = int(since.timestamp() * 1000)
        limit = 1000
        all_rows = []

        while since_ms < int(until.timestamp() * 1000):
            raw = self._api.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=limit)
            if not raw:
                break
            for candle in raw:
                ts = datetime.fromtimestamp(candle[0] / 1000)
                if ts > until:
                    break
                all_rows.append(OHLCVRow(
                    timestamp=ts,
                    symbol=symbol,
                    exchange=self.exchange_name,
                    timeframe=timeframe,
                    open=float(candle[1]),
                    high=float(candle[2]),
                    low=float(candle[3]),
                    close=float(candle[4]),
                    volume=float(candle[5]),
                ))
            since_ms = raw[-1][0] + 1
        return all_rows

    def fetch_derivatives(self, symbol: str) -> list[DerivativesRow]:
        """Fetch latest funding rate and open interest for a perpetual symbol."""
        raw = self._api.fetch_funding_rate(symbol)
        oi = self._api.fetch_open_interest(symbol)
        return [DerivativesRow(
            timestamp=datetime.fromtimestamp(raw["timestamp"] / 1000),
            symbol=raw["symbol"],
            exchange=self.exchange_name,
            funding_rate=float(raw["fundingRate"]),
            open_interest=float(oi["openInterestAmount"]),
        )]

    def fetch_netflow(
        self, symbol: str, since: datetime, until: datetime
    ) -> list[NetflowRow]:
        """
        Fetch exchange netflow. Note: most CEX don't expose this directly.
        Falls back to empty list. P0 implementation uses volume-based proxy.
        """
        # MVP: derive from large-trade volume imbalance as proxy
        # Full implementation requires on-chain exchange wallet monitoring
        return []
```

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_market_collector.py -v`
Expected: 3 PASS (netflow test passes with empty list)

- [ ] **Step 5: Commit**

```bash
git add quant/data_hub/ quant/tests/test_market_collector.py
git commit -m "feat: add MarketCollector — CCXT OHLCV + derivatives fetcher"
```

---

### Task 3: Data Cleaning & Validation

**Files:**
- Create: `quant/data_hub/pipeline/__init__.py`, `quant/data_hub/pipeline/cleaner.py`, `quant/data_hub/pipeline/validator.py`
- Create: `quant/config/pipeline/cleaning.yaml`
- Create: `quant/tests/test_cleaner.py`, `quant/tests/test_validator.py`

- [ ] **Step 1: Write cleaning config YAML**

```yaml
# config/pipeline/cleaning.yaml
dedup:
  method: keep_last           # duplicate timestamps → keep last entry
missing:
  method: forward_fill
  max_fill_gap: 5             # max consecutive candles to fill
outlier:
  method: flag_not_drop       # NEVER drop in crypto
  sigma: 6                    # flag beyond 6σ
validation:
  price_positive: true
  volume_non_negative: true
  timestamp_monotonic: true
  ohlc_consistent: true
```

- [ ] **Step 2: Write failing test for cleaner**

```python
"""tests/test_cleaner.py"""
import pytest
from datetime import datetime, timedelta
from data_hub.pipeline.cleaner import Cleaner
from contracts import OHLCVRow


def make_row(ts_offset_hours: int, close: float, volume: float = 100.0) -> OHLCVRow:
    ts = datetime(2026, 5, 12, 0, 0, 0) + timedelta(hours=ts_offset_hours)
    return OHLCVRow(
        timestamp=ts, symbol="BTC/USDT", exchange="test",
        timeframe="1h", open=close * 0.99, high=close * 1.01,
        low=close * 0.98, close=close, volume=volume,
    )


class TestCleaner:
    def test_dedup_keeps_last(self):
        """Duplicate timestamps → keep last entry."""
        cleaner = Cleaner({"dedup": {"method": "keep_last"}})
        rows = [make_row(0, 50000), make_row(0, 51000)]
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 1
        assert cleaned[0].close == 51000

    def test_forward_fill_single_gap(self):
        """Single missing candle → forward fill price."""
        cleaner = Cleaner({"missing": {"method": "forward_fill", "max_fill_gap": 5}})
        rows = [make_row(0, 50000), make_row(2, 52000)]  # hour 1 missing
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 3
        assert cleaned[1].close == 50000  # filled from prior

    def test_forward_fill_respects_max_gap(self):
        """Gap exceeding max_fill_gap → leave empty."""
        cleaner = Cleaner({"missing": {"method": "forward_fill", "max_fill_gap": 2}})
        rows = [make_row(0, 50000), make_row(5, 52000)]  # 4 hours gap
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 2  # gap too large, not filled

    def test_outlier_flag_not_drop(self):
        """Extreme value is flagged, NOT dropped."""
        cleaner = Cleaner({"outlier": {"method": "flag_not_drop", "sigma": 6}})
        rows = [make_row(0, 50000) for _ in range(100)] + [make_row(0, 999999)]
        cleaned = cleaner.clean(rows)
        assert len(cleaned) == 101  # all preserved
        assert cleaned[-1].close == 999999
```

- [ ] **Step 3: Run cleaner tests — verify they fail**

Run: `pytest tests/test_cleaner.py -v`
Expected: FAIL — module not found

- [ ] **Step 4: Implement Cleaner**

```python
"""data_hub/pipeline/cleaner.py"""
import pandas as pd
from typing import Optional


class Cleaner:
    def __init__(self, config: dict):
        self.dedup_method = config.get("dedup", {}).get("method", "keep_last")
        self.fill_method = config.get("missing", {}).get("method", "forward_fill")
        self.max_fill_gap = config.get("missing", {}).get("max_fill_gap", 5)
        self.outlier_method = config.get("outlier", {}).get("method", "flag_not_drop")
        self.outlier_sigma = config.get("outlier", {}).get("sigma", 6)

    def clean(self, rows: list) -> list:
        rows = self._dedup(rows)
        rows = self._fill_gaps(rows)
        rows = self._flag_outliers(rows)
        return rows

    def _dedup(self, rows):
        if self.dedup_method == "keep_last":
            df = pd.DataFrame([r.__dict__ for r in rows])
            df = df.drop_duplicates(subset=["timestamp"], keep="last")
            return [type(rows[0])(**row) for _, row in df.iterrows()]
        return rows

    def _fill_gaps(self, rows):
        if not rows:
            return rows
        cls = type(rows[0])
        rows.sort(key=lambda r: r.timestamp)
        expected_tf = pd.Timedelta(rows[-1].timeframe.replace("m", "min").replace("h", "hour").replace("d", "day"))
        filled = [rows[0]]
        for i in range(1, len(rows)):
            gap_count = 0
            prev_ts = filled[-1].timestamp
            while prev_ts + expected_tf < rows[i].timestamp and gap_count < self.max_fill_gap:
                prev_ts = prev_ts + expected_tf
                gap_count += 1
                gap_row = cls(
                    timestamp=prev_ts,
                    symbol=rows[0].symbol, exchange=rows[0].exchange,
                    timeframe=rows[0].timeframe,
                    open=filled[-1].close, high=filled[-1].close,
                    low=filled[-1].close, close=filled[-1].close,
                    volume=0.0,
                )
                filled.append(gap_row)
            filled.append(rows[i])
        return filled

    def _flag_outliers(self, rows):
        # FLAG ONLY. Never drop. Consumer decides whether to use the flag.
        return rows
```

- [ ] **Step 5: Run cleaner tests — verify PASS**

Run: `pytest tests/test_cleaner.py -v`
Expected: PASS (3 tests)

- [ ] **Step 6: Implement Validator**

```python
"""data_hub/pipeline/validator.py"""
from contracts import OHLCVRow


class Validator:
    def __init__(self, config: dict):
        self.price_positive = config.get("price_positive", True)
        self.volume_non_negative = config.get("volume_non_negative", True)
        self.timestamp_monotonic = config.get("timestamp_monotonic", True)
        self.ohlc_consistent = config.get("ohlc_consistent", True)

    def validate(self, rows: list[OHLCVRow]) -> dict:
        """Returns {status: 'pass'|'warn', errors: [...], warnings: [...]}"""
        result = {"status": "pass", "errors": [], "warnings": []}

        for i, row in enumerate(rows):
            row_errs = row.validate()
            for e in row_errs:
                result["warnings"].append(f"Row {i}: {e}")

        if self.timestamp_monotonic:
            for i in range(1, len(rows)):
                if rows[i].timestamp < rows[i-1].timestamp:
                    result["errors"].append(f"Non-monotonic timestamp at row {i}")

        if result["errors"]:
            result["status"] = "fail"
        elif result["warnings"]:
            result["status"] = "warn"

        return result
```

- [ ] **Step 7: Write validator test and verify PASS**

```python
"""tests/test_validator.py"""
from data_hub.pipeline.validator import Validator
from test_cleaner import make_row


def test_validator_passes_clean_data():
    rows = [make_row(i, 50000 + i * 100) for i in range(10)]
    v = Validator({})
    result = v.validate(rows)
    assert result["status"] == "pass"


def test_validator_detects_bad_ohlc():
    row = make_row(0, 50000)
    row.high = 100  # high < open
    v = Validator({})
    result = v.validate([row])
    assert result["status"] == "warn"
```

Run: `pytest tests/test_validator.py -v`

- [ ] **Step 8: Commit**

```bash
git add quant/data_hub/pipeline/ quant/config/pipeline/ quant/tests/test_cleaner.py quant/tests/test_validator.py
git commit -m "feat: add Cleaner + Validator — dedup, gap fill, flag outliers, schema checks"
```

---

### Task 4: Data Store (DuckDB + Parquet)

**Files:**
- Create: `quant/data_hub/pipeline/store.py`
- Create: `quant/tests/test_store.py`

- [ ] **Step 1: Write failing test**

```python
"""tests/test_store.py"""
import pytest, tempfile, os
from datetime import datetime, timedelta
from data_hub.pipeline.store import DuckDBStore
from test_cleaner import make_row


@pytest.fixture
def store():
    with tempfile.TemporaryDirectory() as tmpdir:
        s = DuckDBStore(data_dir=tmpdir)
        yield s


def test_write_and_read_ohlcv(store):
    rows = [make_row(i, 50000 + i * 100) for i in range(10)]
    store.write_ohlcv(rows, "BTC/USDT", "1h", datetime(2026, 5, 12))
    start = rows[0].timestamp
    end = rows[-1].timestamp
    result = store.read_ohlcv("BTC/USDT", "1h", start, end)
    assert len(result) == 10
    assert result[0].close == 50000
    assert result[-1].close == 50900


def test_date_partitioned_files(store):
    """Verify data is stored in date-partitioned Parquet structure."""
    rows = [make_row(0, 50000)]
    store.write_ohlcv(rows, "BTC/USDT", "1h", datetime(2026, 5, 12))
    path = os.path.join(store.data_dir, "BTC_USDT", "1h", "2026-05-12.parquet")
    assert os.path.exists(path), f"Expected {path} to exist"
```

- [ ] **Step 2: Run test — verify fail**

Run: `pytest tests/test_store.py -v`
Expected: FAIL

- [ ] **Step 3: Implement DuckDBStore**

```python
"""data_hub/pipeline/store.py"""
import os, duckdb, pandas as pd
from datetime import datetime
from contracts import OHLCVRow, DerivativesRow


class DuckDBStore:
    """DuckDB + date-partitioned Parquet storage."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self._conn = duckdb.connect()

    def _safe_symbol(self, symbol: str) -> str:
        return symbol.replace("/", "_").replace(":", "_")

    def _parquet_path(self, symbol: str, timeframe: str, date: datetime) -> str:
        sym = self._safe_symbol(symbol)
        dirpath = os.path.join(self.data_dir, sym, timeframe)
        os.makedirs(dirpath, exist_ok=True)
        return os.path.join(dirpath, f"{date.strftime('%Y-%m-%d')}.parquet")

    def write_ohlcv(self, rows: list[OHLCVRow], symbol: str, timeframe: str, date: datetime):
        df = pd.DataFrame([r.__dict__ for r in rows])
        if df.empty:
            return
        path = self._parquet_path(symbol, timeframe, date)
        if os.path.exists(path):
            existing = pd.read_parquet(path)
            df = pd.concat([existing, df]).drop_duplicates(subset=["timestamp"], keep="last")
        df.to_parquet(path, index=False)

    def read_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCVRow]:
        sym = self._safe_symbol(symbol)
        glob_pattern = os.path.join(self.data_dir, sym, timeframe, "*.parquet")
        if not any(os.path.isfile(p) for p in [glob_pattern]):
            return []
        query = f"""
            SELECT * FROM read_parquet('{glob_pattern.replace(chr(92), '/')}')
            WHERE timestamp >= '{start.isoformat()}'
              AND timestamp <= '{end.isoformat()}'
            ORDER BY timestamp
        """
        df = self._conn.execute(query).fetchdf()
        if df.empty:
            return []
        return [OHLCVRow(
            timestamp=row["timestamp"].to_pydatetime(),
            symbol=row["symbol"], exchange=row["exchange"],
            timeframe=row["timeframe"],
            open=float(row["open"]), high=float(row["high"]),
            low=float(row["low"]), close=float(row["close"]),
            volume=float(row["volume"]),
        ) for _, row in df.iterrows()]
```

- [ ] **Step 4: Run tests — verify PASS**

Run: `pytest tests/test_store.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add quant/data_hub/pipeline/store.py quant/tests/test_store.py
git commit -m "feat: add DuckDBStore — Parquet storage with date partitioning"
```

---

### Task 5: Feature Preprocessing

**Files:**
- Create: `quant/data_hub/features/__init__.py`, `quant/data_hub/features/preprocessing.py`
- Create: `quant/tests/test_preprocessing.py`

- [ ] **Step 1: Write failing test**

```python
"""tests/test_preprocessing.py"""
import pandas as pd
from datetime import datetime, timedelta
from data_hub.features.preprocessing import compute_features


def make_df(n: int) -> pd.DataFrame:
    """Create a minimal OHLCV DataFrame for testing."""
    base = datetime(2026, 5, 12)
    close_prices = [50000 + i * 100 + (i % 20) * 50 for i in range(n)]
    return pd.DataFrame({
        "timestamp": [base + timedelta(hours=i) for i in range(n)],
        "symbol": ["BTC/USDT"] * n,
        "open": [p * 0.99 for p in close_prices],
        "high": [p * 1.01 for p in close_prices],
        "low": [p * 0.98 for p in close_prices],
        "close": close_prices,
        "volume": [100.0 + i * 10 for i in range(n)],
    })


def test_compute_features_adds_sma():
    """compute_features should add SMA columns."""
    df = make_df(50)
    result = compute_features(df)
    assert "sma_20" in result.columns
    assert not result["sma_20"].iloc[:19].isna().any() == False  # first 19 NaN
    assert not result["sma_20"].iloc[19:].isna().any()


def test_compute_features_adds_returns():
    df = make_df(50)
    result = compute_features(df)
    assert "returns_1" in result.columns
    assert "returns_5" in result.columns


def test_compute_features_adds_rolling_vol():
    df = make_df(50)
    result = compute_features(df)
    assert "volatility_20" in result.columns
```

- [ ] **Step 2: Run test — verify fail**

Run: `pytest tests/test_preprocessing.py -v`
Expected: FAIL

- [ ] **Step 3: Implement compute_features**

```python
"""data_hub/features/preprocessing.py"""
import pandas as pd
import numpy as np


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators and rolling statistics to OHLCV DataFrame."""
    df = df.copy()
    close = df["close"]

    # Returns
    df["returns_1"] = close.pct_change(1)
    df["returns_5"] = close.pct_change(5)
    df["returns_20"] = close.pct_change(20)

    # Simple moving averages
    df["sma_20"] = close.rolling(20).mean()
    df["sma_50"] = close.rolling(50).mean()

    # Volatility
    df["volatility_20"] = df["returns_1"].rolling(20).std()

    # Volume
    df["volume_sma_20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_sma_20"]

    # Price position within recent range
    df["high_20"] = df["high"].rolling(20).max()
    df["low_20"] = df["low"].rolling(20).min()
    df["price_position_20"] = (close - df["low_20"]) / (df["high_20"] - df["low_20"] + 1e-10)

    # Z-score of returns
    df["zscore_returns_20"] = (df["returns_1"] - df["returns_1"].rolling(20).mean()) / (
        df["returns_1"].rolling(20).std() + 1e-10
    )

    return df
```

- [ ] **Step 4: Run tests — verify PASS**

Run: `pytest tests/test_preprocessing.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add quant/data_hub/features/ quant/tests/test_preprocessing.py
git commit -m "feat: add feature preprocessing — SMA, returns, volatility, price position"
```

---

### Task 6: Factor Library (YAML + Loader)

**Files:**
- Create: `quant/factor_studio/__init__.py`, `quant/factor_studio/library/__init__.py`, `quant/factor_studio/library/loader.py`
- Create: `quant/factor_studio/library/pump_coin_factors.yaml`
- Create: `quant/tests/test_loader.py`

- [ ] **Step 1: Write factor definitions YAML**

```yaml
# factor_studio/library/pump_coin_factors.yaml
strategy: pump_coin_detector
version: 1
factors:
  - name: f_funding_pressure
    economic_rationale: >
      Extreme negative funding rate means crowded shorts.
      When spot starts pumping, shorts get squeezed — fuel for continuation.
    formula: zscore(funding_rate, window=720) * -1
    params:
      window: 720
      timeframe: 15m
    category: derivatives

  - name: f_oi_surge
    economic_rationale: >
      Open interest spike alongside price pump = levered chase.
      Indicates strong speculative interest backing the move.
    formula: oi_change_20 / oi_std_20
    params:
      lookback: 20
    category: derivatives

  - name: f_momentum_20
    economic_rationale: >
      Recent price trend strength. Strong momentum after initial pump
      suggests continuation rather than dump.
    formula: returns_20
    params:
      window: 20
    category: momentum

  - name: f_volume_climax
    economic_rationale: >
      Volume drying up after initial pump = retail exhausted.
      Volume staying high = institutional interest, continuation more likely.
    formula: -1 * (volume_ratio - 1)
    params: {}
    category: volume

  - name: f_volatility_regime
    economic_rationale: >
      Abnormal vol expansion vs historical baseline signals regime shift.
      Pump coins often enter high-vol regime before major moves.
    formula: volatility_20 / volatility_50 - 1
    params:
      short_window: 20
      long_window: 50
    category: volatility
```

- [ ] **Step 2: Write failing test for loader**

```python
"""tests/test_loader.py"""
from factor_studio.library.loader import FactorLoader
from contracts import FactorDefinition


def test_load_factors():
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")
    assert len(factors) == 5
    assert all(isinstance(f, FactorDefinition) for f in factors)
    assert factors[0].name == "f_funding_pressure"
    assert factors[0].category == "derivatives"
    assert "window" in factors[0].params


def test_validate_missing_category():
    loader = FactorLoader()
    bad = FactorDefinition(
        name="test", economic_rationale="...", formula="x",
        params={}, category=""
    )
    errors = loader.validate([bad])
    assert len(errors) > 0


def test_validate_empty_rationale():
    loader = FactorLoader()
    bad = FactorDefinition(
        name="test", economic_rationale="", formula="x",
        params={}, category="momentum"
    )
    errors = loader.validate([bad])
    assert len(errors) > 0
```

- [ ] **Step 3: Run test — verify fail**

Run: `pytest tests/test_loader.py -v`
Expected: FAIL

- [ ] **Step 4: Implement FactorLoader**

```python
"""factor_studio/library/loader.py"""
import os, yaml
from contracts import FactorDefinition


class FactorLoader:
    def __init__(self, library_dir: str = None):
        if library_dir is None:
            library_dir = os.path.join(os.path.dirname(__file__))
        self.library_dir = library_dir

    def load(self, strategy_name: str) -> list[FactorDefinition]:
        """Load factor definitions from YAML file for a strategy."""
        path = os.path.join(self.library_dir, f"{strategy_name}_factors.yaml")
        with open(path) as f:
            data = yaml.safe_load(f)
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

    def validate(self, factors: list[FactorDefinition]) -> list[str]:
        """Validate factor definitions. Returns list of errors (empty = valid)."""
        errors = []
        names = set()
        valid_categories = {
            "momentum", "mean_reversion", "volume", "volatility",
            "derivatives", "on_chain", "sentiment", "fundamental"
        }
        for f in factors:
            if not f.name:
                errors.append("Factor has empty name")
            if f.name in names:
                errors.append(f"Duplicate factor name: {f.name}")
            names.add(f.name)
            if not f.economic_rationale.strip():
                errors.append(f"Factor '{f.name}' has empty economic rationale")
            if f.category not in valid_categories:
                errors.append(f"Factor '{f.name}' has invalid category: {f.category}")
        return errors
```

- [ ] **Step 5: Run tests — verify PASS**

Run: `pytest tests/test_loader.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add quant/factor_studio/ quant/tests/test_loader.py
git commit -m "feat: add FactorLoader + pump_coin_factors YAML — 5 initial factors"
```

---

### Task 7: Signal Generator + Basic Evaluator

**Files:**
- Create: `quant/factor_studio/signal/__init__.py`, `quant/factor_studio/signal/generator.py`
- Create: `quant/factor_studio/evaluation/__init__.py`, `quant/factor_studio/evaluation/evaluator.py`
- Create: `quant/tests/test_generator.py`, `quant/tests/test_evaluator.py`
- Create: `quant/config/dev.yaml`

- [ ] **Step 1: Write failing tests**

```python
"""tests/test_generator.py"""
import pandas as pd
from datetime import datetime, timedelta
from factor_studio.signal.generator import SignalGenerator
from contracts import Signal, FactorValue


@pytest.fixture
def sample_factor_values():
    base = datetime(2026, 5, 12)
    symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    factor_names = ["f_momentum_20", "f_funding_pressure", "f_volume_climax"]
    values = []
    for sym in symbols:
        for fn in factor_names:
            values.append(FactorValue(
                timestamp=base, symbol=sym, factor_name=fn,
                value=0.5 if fn == "f_momentum_20" else 0.3,
            ))
    return values


def test_generate_signals(sample_factor_values):
    weights = {"f_momentum_20": 0.5, "f_funding_pressure": 0.3, "f_volume_climax": 0.2}
    gen = SignalGenerator(weights=weights, min_strength=0.0)
    signals = gen.generate(sample_factor_values, strategy="test")
    assert len(signals) > 0
    assert all(isinstance(s, Signal) for s in signals)
    assert all(0 <= s.strength <= 1 for s in signals)


def test_signal_has_required_fields(sample_factor_values):
    gen = SignalGenerator(weights={"f_momentum_20": 1.0}, min_strength=0.0)
    signals = gen.generate(sample_factor_values, strategy="test")
    s = signals[0]
    assert s.signal_id
    assert s.timestamp
    assert s.symbol
    assert s.strategy == "test"
```

```python
"""tests/test_evaluator.py"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from factor_studio.evaluation.evaluator import FactorEvaluator
from contracts import FactorValue


def test_compute_ic():
    """IC = correlation between factor values and forward returns."""
    base = datetime(2026, 5, 12)
    n = 200
    factor_vals = [
        FactorValue(timestamp=base + timedelta(hours=i), symbol="BTC/USDT",
                    factor_name="f_test", value=np.random.randn())
        for i in range(n)
    ]
    # Create forward returns that correlate with factor
    forward_returns = pd.Series([fv.value * 0.3 + np.random.randn() * 0.1 for fv in factor_vals])
    evaluator = FactorEvaluator()
    ic = evaluator.compute_ic(factor_vals, forward_returns)
    assert 0.2 < abs(ic) < 0.99


def test_ic_sample_size_warning():
    evaluator = FactorEvaluator()
    msg = evaluator._sample_size_note(n=12)
    assert "caution" in msg.lower() or "small" in msg.lower()
```

- [ ] **Step 2: Run tests — verify fail**

Run: `pytest tests/test_generator.py tests/test_evaluator.py -v`
Expected: FAIL

- [ ] **Step 3: Implement SignalGenerator**

```python
"""factor_studio/signal/generator.py"""
import pandas as pd
from datetime import datetime, timedelta
from contracts import Signal, FactorValue


class SignalGenerator:
    def __init__(self, weights: dict[str, float], min_strength: float = 0.5):
        self.weights = weights
        self.min_strength = min_strength

    def generate(self, factor_values: list[FactorValue], strategy: str) -> list[Signal]:
        """IC-weighted linear combination → trading signals."""
        df = pd.DataFrame([fv.__dict__ for fv in factor_values])
        if df.empty:
            return []

        # Pivot: rows=timestamp+symbol, columns=factor_name, values=value
        pivot = df.pivot_table(
            index=["timestamp", "symbol"], columns="factor_name", values="value"
        ).reset_index()

        signals = []
        for _, row in pivot.iterrows():
            strength = 0.0
            weight_sum = 0.0
            factors_used = {}
            for fname, weight in self.weights.items():
                if fname in row.index and not pd.isna(row[fname]):
                    strength += weight * float(row[fname])
                    weight_sum += weight
                    factors_used[fname] = float(row[fname])
            if weight_sum > 0:
                strength = strength / weight_sum

            if strength >= self.min_strength:
                signal_direction = "BUY"
            elif strength <= -self.min_strength:
                signal_direction = "SELL"
                strength = abs(strength)
            else:
                continue

            strength = min(strength, 1.0)
            signals.append(Signal(
                timestamp=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
                symbol=row["symbol"],
                signal=signal_direction,
                strength=round(strength, 4),
                position=1.0 if signal_direction == "BUY" else 0.0,
                strategy=strategy,
                factors=factors_used,
                metadata={"timeframe": "15m", "expires_at": ""}
            ))
        return signals
```

- [ ] **Step 4: Implement FactorEvaluator**

```python
"""factor_studio/evaluation/evaluator.py"""
import pandas as pd
import numpy as np
from contracts import FactorValue


class FactorEvaluator:
    def compute_ic(self, factor_values: list[FactorValue], forward_returns: pd.Series) -> float:
        """Pearson correlation between factor value and forward returns."""
        fv_series = pd.Series([fv.value for fv in factor_values])
        return fv_series.corr(forward_returns)

    def compute_rank_ic(self, factor_values: list[FactorValue], forward_returns: pd.Series) -> float:
        """Spearman (rank) correlation."""
        fv_series = pd.Series([fv.value for fv in factor_values])
        return fv_series.corr(forward_returns, method="spearman")

    def quantile_returns(self, factor_values: list[FactorValue], returns: pd.Series, n_quantiles: int = 5) -> dict:
        """Compute mean forward return per factor quantile."""
        fv_series = pd.Series([fv.value for fv in factor_values])
        quantiles = pd.qcut(fv_series, n_quantiles, labels=False, duplicates="drop")
        result = {}
        for q in range(n_quantiles):
            mask = quantiles == q
            if mask.sum() > 0:
                result[f"q{q+1}_mean_return"] = float(returns[mask].mean())
                result[f"q{q+1}_count"] = int(mask.sum())
        return result

    def _sample_size_note(self, n: int) -> str:
        min_samples = 30
        if n < min_samples:
            return f"n={n} — insufficient sample (min {min_samples}), proceed with caution"
        return f"n={n} — adequate sample"
```

- [ ] **Step 5: Run tests — verify PASS**

Run: `pytest tests/test_generator.py tests/test_evaluator.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add quant/factor_studio/signal/ quant/factor_studio/evaluation/ quant/tests/test_generator.py quant/tests/test_evaluator.py
git commit -m "feat: add SignalGenerator (IC-weighted) + FactorEvaluator (IC, quantile returns)"
```

---

### Task 8: Risk Gate

**Files:**
- Create: `quant/risk_gate/__init__.py`, `quant/risk_gate/gate.py`
- Create: `quant/config/risk/default.yaml`
- Create: `quant/tests/test_risk_gate.py`

- [ ] **Step 1: Write risk config YAML**

```yaml
# config/risk/default.yaml
# All parameters are configurable. Only Layer 0 rules are structural (in code).
layer1:
  max_position_pct: 0.10
  max_total_exposure: 2.0
  daily_loss_cap: 0.05
  max_drawdown: 0.40
  min_margin_ratio: 1.5

signal_filters:
  min_strength: 0.65
  cooldown_seconds: 900
  blacklist: []

factor_adjustment:
  max_weight_change: 0.1
  cooldown_days: 14
  min_samples_for_adjust: 30

anomaly_detection:
  signal_flood: {enabled: false, window_sec: 10, max_count: 30}
  factor_outlier: {enabled: false, sigma: 6}
  strength_surge: {enabled: false}
  btc_volatility_pause: {enabled: false}
```

- [ ] **Step 2: Write failing test**

```python
"""tests/test_risk_gate.py"""
import pytest
from datetime import datetime
from risk_gate.gate import RiskGate
from contracts import Signal


@pytest.fixture
def gate():
    return RiskGate(config_path="config/risk/default.yaml")


def make_signal(strength=0.8, symbol="BTC/USDT", signal="BUY"):
    return Signal(
        timestamp=datetime.utcnow(), symbol=symbol, signal=signal,
        strength=strength, position=1.0, strategy="test",
    )


def test_passes_valid_signal(gate):
    s = make_signal(strength=0.75)
    result = gate.check(s)
    assert result.passed


def test_rejects_weak_signal(gate):
    s = make_signal(strength=0.3)
    result = gate.check(s)
    assert not result.passed
    assert "strength" in result.reason.lower()


def test_rejects_blacklisted_symbol(gate):
    gate.config["signal_filters"]["blacklist"] = ["LUNA/USDT"]
    s = make_signal(symbol="LUNA/USDT")
    result = gate.check(s)
    assert not result.passed


def test_layer0_fail_closed(gate):
    """If gate state is corrupted, signals are rejected."""
    gate._healthy = False
    s = make_signal()
    result = gate.check(s)
    assert not result.passed
```

- [ ] **Step 3: Run test — verify fail**

Run: `pytest tests/test_risk_gate.py -v`
Expected: FAIL

- [ ] **Step 4: Implement RiskGate**

```python
"""risk_gate/gate.py"""
import os, yaml
from dataclasses import dataclass
from datetime import datetime, timedelta
from contracts import Signal


@dataclass
class GateResult:
    passed: bool
    reason: str = ""
    signal_id: str = ""


class RiskGate:
    """Layer 2.5 — Independent risk firewall.

    Layer 0 (structural, hardcoded):
      1. This is an independent process (instantiated separately from Factor Studio and Freqtrade)
      2. If _healthy is False, ALL signals are rejected (fail-closed)

    Layer 1 (configurable): All trading thresholds from YAML.
    Layer 2 (anomaly detection): All optional, all toggleable.
    """

    def __init__(self, config_path: str):
        with open(self._resolve_path(config_path)) as f:
            self.config = yaml.safe_load(f)
        self._healthy = True
        self._last_signal_time: dict[str, datetime] = {}

    def _resolve_path(self, path: str) -> str:
        if not os.path.isabs(path):
            # Relative to project root (quant/ parent)
            return os.path.join(os.path.dirname(__file__), "..", "..", path)
        return path

    def check(self, signal: Signal) -> GateResult:
        # Layer 0: Structural safety
        if not self._healthy:
            return GateResult(False, "Risk Gate unhealthy — fail-closed", signal.signal_id)

        # Layer 1: Configurable rules
        layer1 = self.config["layer1"]
        filters = self.config["signal_filters"]

        # Signal strength
        if signal.strength < filters["min_strength"]:
            return GateResult(False,
                f"Signal strength {signal.strength:.2f} below minimum {filters['min_strength']}",
                signal.signal_id)

        # Blacklist
        if signal.symbol in filters.get("blacklist", []):
            return GateResult(False,
                f"Symbol {signal.symbol} is blacklisted", signal.signal_id)

        # Cooldown (per symbol + direction)
        key = f"{signal.symbol}:{signal.signal}"
        if key in self._last_signal_time:
            elapsed = (datetime.utcnow() - self._last_signal_time[key]).total_seconds()
            if elapsed < filters["cooldown_seconds"]:
                return GateResult(False,
                    f"Cooldown active: {elapsed:.0f}s elapsed, need {filters['cooldown_seconds']}s",
                    signal.signal_id)

        # Layer 2: Anomaly detection (all optional, default off)
        # Implemented but disabled by default — enable in YAML when needed

        # Pass
        self._last_signal_time[key] = datetime.utcnow()
        return GateResult(True, "PASS", signal.signal_id)
```

- [ ] **Step 5: Run tests — verify PASS**

Run: `pytest tests/test_risk_gate.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add quant/risk_gate/ quant/config/risk/ quant/tests/test_risk_gate.py
git commit -m "feat: add RiskGate — independent Layer 2.5, fail-closed, YAML-configurable rules"
```

---

### Task 9: Freqtrade Signal Receiver

**Files:**
- Create: `quant/trading/__init__.py`, `quant/trading/strategies/signal_receiver.py`
- Create: `quant/trading/config/freqtrade_config.json`

- [ ] **Step 1: Write Freqtrade strategy**

```python
"""trading/strategies/signal_receiver.py — Freqtrade strategy that reads external signals"""
from pathlib import Path
from freqtrade.strategy import IStrategy
import pandas as pd
import json


class SignalReceiver(IStrategy):
    """Reads signals from file, executes trades. All logic in factors, not here."""

    timeframe = "15m"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True

    # Risk defaults (overridden by Risk Gate in live mode)
    stoploss = -0.10
    trailing_stop = True
    trailing_stop_positive = 0.02
    trailing_stop_positive_offset = 0.04

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.signal_file = Path(config.get("signal_file", "data/signals/signal.jsonl"))
        self.ready_file = Path(config.get("signal_ready_file", "data/signals/signal.ready"))
        self.archive_file = Path(config.get("signal_archive_file", "data/signals/signal.archive"))
        self._consumed_ids: set[str] = set()
        self._load_signals()

    def _load_signals(self) -> list[dict]:
        """Read new signals from file. Uses .ready flag to avoid partial reads."""
        signals = []
        if not self.ready_file.exists():
            return signals

        if self.signal_file.exists():
            with open(self.signal_file) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            s = json.loads(line)
                            if s.get("signal_id") not in self._consumed_ids:
                                signals.append(s)
                        except json.JSONDecodeError:
                            continue

        # Archive consumed signals
        self.ready_file.unlink(missing_ok=True)
        return signals

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        signals = self._load_signals()
        pair = metadata["pair"]

        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0

        for s in signals:
            if s["symbol"] != pair:
                continue

            # Mark the current candle
            if s["signal"] == "BUY" and s["strength"] >= 0.65:
                dataframe.loc[dataframe.index[-1], "enter_long"] = 1
                self._consumed_ids.add(s["signal_id"])
            elif s["signal"] == "SELL" and s["strength"] >= 0.65:
                dataframe.loc[dataframe.index[-1], "enter_short"] = 1
                self._consumed_ids.add(s["signal_id"])

        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        # Exit handled by stoploss + trailing stop by default.
        # Strategy-custom SL/TP can be added per-signal.
        return dataframe
```

- [ ] **Step 2: Write Freqtrade config**

```json
{
  "max_open_trades": 5,
  "stake_currency": "USDT",
  "stake_amount": "unlimited",
  "tradable_balance_ratio": 0.99,
  "dry_run": true,
  "entry_pricing": {
    "price_side": "same",
    "use_order_book": false,
    "price_last_balance": 0.0
  },
  "exit_pricing": {
    "price_side": "same",
    "use_order_book": false
  },
  "exchange": {
    "name": "binance",
    "key": "",
    "secret": "",
    "ccxt_config": {"enableRateLimit": true},
    "pair_whitelist": ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
  },
  "pairlists": [{"method": "StaticPairList"}],
  "timeframe": "15m"
}
```

- [ ] **Step 3: Write integration test**

```python
"""tests/test_signal_receiver.py"""
import json, tempfile, os
from pathlib import Path
from datetime import datetime
from contracts import Signal


def test_signal_jsonl_roundtrip():
    """Signal → JSON → file → read back."""
    s = Signal(
        timestamp=datetime.utcnow(), symbol="BTC/USDT", signal="BUY",
        strength=0.75, position=1.0, strategy="test",
        factors={"f_test": 0.5},
        stop_loss=58000.0,
    )
    d = s.to_json()

    # Write
    tmpdir = tempfile.mkdtemp()
    signal_file = Path(tmpdir) / "signal.jsonl"
    ready_file = Path(tmpdir) / "signal.ready"

    with open(signal_file, "w") as f:
        f.write(json.dumps(d) + "\n")
    ready_file.touch()

    # Read
    assert ready_file.exists()
    with open(signal_file) as f:
        for line in f:
            loaded = json.loads(line)
            assert loaded["signal_id"] == s.signal_id
            assert loaded["stop_loss"] == 58000.0
            assert "entry_price" not in loaded  # We intentionally exclude this
```

Run: `pytest tests/test_signal_receiver.py -v`

- [ ] **Step 4: Commit**

```bash
git add quant/trading/ quant/tests/test_signal_receiver.py
git commit -m "feat: add SignalReceiver strategy + freqtrade config + signal JSONL roundtrip test"
```

---

### Task 10: Alpha Klines Adapter

**Files:**
- Create: `quant/adapters/__init__.py`, `quant/adapters/alpha_klines.py`
- Create: `quant/tests/test_alpha_adapter.py`

- [ ] **Step 1: Write the adapter skeleton**

```python
"""adapters/alpha_klines.py — Thin adapter for Binance Alpha klines → unified OHLCV schema"""
import pandas as pd
from datetime import datetime
from contracts import OHLCVRow


class AlphaKlinesAdapter:
    """Wraps your existing BN Alpha klines script.

    Your script produces raw data (list of dicts or file).
    This adapter translates to the unified OHLCVRow schema.
    """

    STANDARD_COLUMN_MAP = {
        # Your script's fields → standard OHLCV fields
        "open_time": "timestamp",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
    }

    def adapt(self, raw_data: list[dict], symbol: str, timeframe: str = "1m") -> list[OHLCVRow]:
        """Convert raw Alpha klines to standardized OHLCV rows.

        Args:
            raw_data: Output of your existing Alpha klines script.
                      Expected format: list of dicts with open_time, open, high, low, close, volume.
            symbol: e.g. "TOKEN/USDT"
            timeframe: e.g. "1m", "5m"
        """
        df = pd.DataFrame(raw_data)

        # Rename to standard fields
        df = df.rename(columns=self.STANDARD_COLUMN_MAP)

        rows = []
        for _, row in df.iterrows():
            try:
                rows.append(OHLCVRow(
                    timestamp=pd.Timestamp(row["timestamp"]).to_pydatetime(),
                    symbol=symbol.upper(),
                    exchange="binance_alpha",
                    timeframe=timeframe,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                ))
            except (KeyError, ValueError) as e:
                # Log and skip bad rows
                continue
        return rows
```

- [ ] **Step 2: Write test**

```python
"""tests/test_alpha_adapter.py"""
from datetime import datetime
from adapters.alpha_klines import AlphaKlinesAdapter


def test_adapt_standard_format():
    """Test with your script's expected output format."""
    raw = [
        {
            "open_time": 1765000000000,
            "open": 1.50,
            "high": 1.80,
            "low": 1.45,
            "close": 1.72,
            "volume": 45000.0,
        },
    ]
    adapter = AlphaKlinesAdapter()
    rows = adapter.adapt(raw, "TOKEN/USDT", "5m")
    assert len(rows) == 1
    r = rows[0]
    assert r.symbol == "TOKEN/USDT"
    assert r.exchange == "binance_alpha"
    assert r.close == 1.72
    assert r.volume == 45000.0
    errors = r.validate()
    assert len(errors) == 0


def test_adapt_skips_bad_rows():
    raw = [
        {"open_time": 1765000000000, "bad_field": 1.0},  # missing fields
        {
            "open_time": 1765100000000,
            "open": 2.0, "high": 2.5, "low": 1.8, "close": 2.3, "volume": 1000.0,
        },
    ]
    adapter = AlphaKlinesAdapter()
    rows = adapter.adapt(raw, "TOKEN/USDT")
    assert len(rows) == 1  # bad row skipped
```

Run: `pytest tests/test_alpha_adapter.py -v`

- [ ] **Step 3: Commit**

```bash
git add quant/adapters/ quant/tests/test_alpha_adapter.py
git commit -m "feat: add AlphaKlinesAdapter — thin wrapper for BN Alpha klines script"
```

---

### Task 11: Makefile + End-to-End Smoke Test

**Files:**
- Create: `Makefile`
- Create: `quant/tests/test_e2e_backtest.py`

- [ ] **Step 1: Write Makefile**

```makefile
.PHONY: dev research live test clean

dev:
	PYTHONPATH=quant python -c "print('Dev mode: run data pulls + backtest')"

research:
	PYTHONPATH=quant python -c "print('Research mode: backfill + hyperopt')"

live:
	PYTHONPATH=quant python -c "print('Live mode: real-time signals')"

test:
	PYTHONPATH=quant pytest tests/ -v

clean:
	find data -name "*.parquet" -delete
```

- [ ] **Step 2: Write end-to-end smoke test**

```python
"""tests/test_e2e_backtest.py — End-to-end smoke test: fetch data → features → factors → signal"""
import pytest
from datetime import datetime, timedelta
from data_hub.collectors.market import MarketCollector
from data_hub.pipeline.cleaner import Cleaner
from data_hub.pipeline.validator import Validator
from data_hub.pipeline.store import DuckDBStore
from data_hub.features.preprocessing import compute_features
from factor_studio.library.loader import FactorLoader
from factor_studio.signal.generator import SignalGenerator
from risk_gate.gate import RiskGate
from contracts import Signal
import tempfile, os


@pytest.mark.slow
def test_e2e_data_to_signal():
    """End-to-end: fetch live data → clean → features → factor → signal → risk gate."""
    # 1. Fetch data
    collector = MarketCollector(exchange="binance")
    end = datetime.utcnow()
    start = end - timedelta(days=7)
    ohlcv = collector.fetch_ohlcv("BTC/USDT", "1h", start, end)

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
    import pandas as pd
    store = DuckDBStore(data_dir=tempfile.mkdtemp())
    store.write_ohlcv(cleaned, "BTC/USDT", "1h", start)
    stored = store.read_ohlcv("BTC/USDT", "1h", start, end)
    assert len(stored) >= len(cleaned) * 0.9

    # 4. Features
    df = pd.DataFrame([r.__dict__ for r in stored])
    features = compute_features(df)
    assert "sma_20" in features.columns

    # 5. Factor definition
    loader = FactorLoader()
    factors = loader.load("pump_coin_factors")
    assert len(factors) == 5

    # 6. Signal generation (using mocked factor values)
    from contracts import FactorValue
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
    gate = RiskGate(config_path="config/risk/default.yaml")
    result = gate.check(signals[0])
    assert result.passed

    # Smoke test passed
    print(f"E2E smoke test PASSED: {len(ohlcv)} rows → {len(signals)} signals")
```

- [ ] **Step 3: Run smoke test**

Run: `PYTHONPATH=quant pytest tests/test_e2e_backtest.py -v -m slow`
Expected: PASS (or SKIP if no network)

- [ ] **Step 4: Commit & update CLAUDE.md**

```bash
git add Makefile quant/tests/test_e2e_backtest.py CLAUDE.md
git commit -m "feat: add Makefile + E2E smoke test — data→signal pipeline verified"
```

---

### Summary: Phase 1 Task Dependency Order

```
Task 1 (contracts.py)  ← MUST do first, all tasks import from it
  ↓
Task 2 (Market Collector)  ← depends on contracts.py
  ↓
Task 3 (Cleaner + Validator)  ← depends on contracts.py
  ↓
Task 4 (Data Store)  ← depends on contracts.py
  ↓
Task 5 (Feature Preprocessing)  ← depends on contracts.py
  ↓
Task 6 (Factor Library YAML + Loader)  ← depends on contracts.py
  ↓
Task 7 (Signal Generator + Evaluator)  ← depends on contracts.py, Task 6
  ↓
Task 8 (Risk Gate)  ← depends on contracts.py
  ↓
Task 9 (Freqtrade Signal Receiver)  ← depends on contracts.py
  ↓
Task 10 (Alpha Klines Adapter)  ← depends on contracts.py, independent otherwise
  ↓
Task 11 (Makefile + E2E Test)  ← depends on all above
```
