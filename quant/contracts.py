"""Global interface definitions. Every module imports from here."""
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional, Protocol, runtime_checkable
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
        if self.high < self.low: errors.append("high < low")
        if self.high <= 0: errors.append("high must be positive")
        if self.low <= 0: errors.append("low must be positive")
        if self.close <= 0: errors.append("close must be positive")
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

    def validate(self) -> list[str]:
        errors = []
        if abs(self.netflow - (self.inflow - self.outflow)) > 1e-9:
            errors.append("netflow != inflow - outflow")
        return errors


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
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    symbol: str = ""
    signal: str = ""        # Spot:    "BUY" | "SELL" | "CLOSE"
                             # Futures: "OPEN_LONG" | "CLOSE_LONG" | "OPEN_SHORT" | "CLOSE_SHORT"
                             # BUY = OPEN_LONG, SELL = CLOSE_LONG (spot alias, backward-compat)
    strength: float = 0.0   # 0.0–1.0
    position: float = 0.0   # Target position (0.0 = close all)
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    strategy: str = ""
    factors: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=lambda: {"timeframe": "15m", "expires_at": ""})

    def to_json(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.astimezone(timezone.utc).isoformat()
        if d["stop_loss"] is None: del d["stop_loss"]
        if d["take_profit"] is None: del d["take_profit"]
        return d


# --- Store protocol ---

@runtime_checkable
class DataStoreProtocol(Protocol):
    """Interface for data storage backends. Implementations: DuckDBStore."""
    def write_ohlcv(self, rows: list[OHLCVRow]) -> None: ...
    def read_ohlcv(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[OHLCVRow]: ...
    def write_derivatives(self, rows: list[DerivativesRow]) -> None: ...
    def read_derivatives(self, symbol: str, start: datetime, end: datetime) -> list[DerivativesRow]: ...
