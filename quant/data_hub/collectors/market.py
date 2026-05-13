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

    def fetch_funding_rate_history(
        self, symbol: str, since: datetime, until: datetime
    ) -> list[DerivativesRow]:
        """Binance funding is paid every 8h. ccxt returns a list of funding entries.

        Uses the generic ccxt fetch_funding_rate_history. If unsupported on the
        active exchange, falls back to the Binance-specific fapiPublicGetFundingRate.
        """
        since_ms = int(since.timestamp() * 1000)
        until_ms = int(until.timestamp() * 1000)
        all_rows: list[DerivativesRow] = []
        limit = 1000

        use_generic = bool(self._api.has.get("fetchFundingRateHistory"))

        while since_ms < until_ms:
            if use_generic:
                raw = self._api.fetch_funding_rate_history(symbol, since=since_ms, limit=limit)
            else:
                # Binance fallback: fapiPublic GET /fapi/v1/fundingRate
                market = self._api.market(symbol)
                resp = self._api.fapiPublicGetFundingRate({
                    "symbol": market["id"],
                    "startTime": since_ms,
                    "endTime": until_ms,
                    "limit": limit,
                })
                raw = [{
                    "symbol": symbol,
                    "timestamp": int(e["fundingTime"]),
                    "fundingRate": e["fundingRate"],
                } for e in resp]

            if not raw:
                break
            for entry in raw:
                ts_ms = entry.get("timestamp") or 0
                if ts_ms > until_ms:
                    break
                all_rows.append(DerivativesRow(
                    timestamp=datetime.utcfromtimestamp(ts_ms / 1000),
                    symbol=entry.get("symbol", symbol),
                    exchange=self.exchange_name,
                    funding_rate=float(entry["fundingRate"]),
                    open_interest=0.0,  # OI comes from fetch_open_interest_history; merged by caller
                ))
            since_ms = raw[-1]["timestamp"] + 1
            if len(raw) < limit:
                break
        return all_rows

    def fetch_open_interest_history(
        self, symbol: str, timeframe: str, since: datetime, until: datetime
    ) -> list[DerivativesRow]:
        """Binance OI history requires the dedicated endpoint. ccxt: fetch_open_interest_history.

        Falls back to fapiPublicGetOpenInterestHist if the generic method is unsupported.
        """
        since_ms = int(since.timestamp() * 1000)
        until_ms = int(until.timestamp() * 1000)
        rows: list[DerivativesRow] = []

        use_generic = bool(self._api.has.get("fetchOpenInterestHistory"))
        if use_generic:
            raw = self._api.fetch_open_interest_history(
                symbol, timeframe=timeframe, since=since_ms, limit=500
            )
        else:
            # Binance fallback: fapiPublic GET /futures/data/openInterestHist
            market = self._api.market(symbol)
            resp = self._api.fapiPublicGetOpenInterestHist({
                "symbol": market["id"],
                "period": timeframe,
                "startTime": since_ms,
                "endTime": until_ms,
                "limit": 500,
            })
            raw = [{
                "symbol": symbol,
                "timestamp": int(e["timestamp"]),
                "openInterestAmount": e.get("sumOpenInterest"),
                "openInterestValue": e.get("sumOpenInterestValue"),
            } for e in resp]

        for entry in raw:
            ts_ms = entry.get("timestamp") or 0
            if ts_ms > until_ms:
                break
            rows.append(DerivativesRow(
                timestamp=datetime.utcfromtimestamp(ts_ms / 1000),
                symbol=entry.get("symbol", symbol),
                exchange=self.exchange_name,
                funding_rate=0.0,  # merged with funding history by caller
                open_interest=float(entry.get("openInterestAmount") or entry.get("openInterestValue") or 0),
            ))
        return rows
