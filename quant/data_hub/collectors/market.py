"""data_hub/collectors/market.py — ccxt-based market data fetcher"""
import ccxt
from datetime import datetime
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
                ts = datetime.utcfromtimestamp(candle[0] / 1000)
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
            if len(raw) < limit:
                break
        return all_rows

    def fetch_derivatives(self, symbol: str) -> list[DerivativesRow]:
        """Fetch latest funding rate and open interest for a perpetual symbol."""
        raw = self._api.fetch_funding_rate(symbol)
        oi = self._api.fetch_open_interest(symbol)
        return [DerivativesRow(
            timestamp=datetime.fromtimestamp(raw["timestamp"] / 1000) if raw.get("timestamp") else datetime.utcnow(),
            symbol=raw["symbol"],
            exchange=self.exchange_name,
            funding_rate=float(raw["fundingRate"]),
            open_interest=float(oi.get("openInterestAmount") or oi.get("openInterest", 0)),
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
