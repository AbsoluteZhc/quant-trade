"""data_hub/collectors/market.py — ccxt-based market data fetcher"""
import ccxt
import calendar
from datetime import datetime
from contracts import OHLCVRow, DerivativesRow, NetflowRow


def _to_epoch_ms(dt: datetime) -> int:
    """Convert a naive UTC datetime to epoch milliseconds.

    datetime.timestamp() on a naive datetime interprets it as *local* time,
    which is wrong on non-UTC machines (e.g. CST = +8 h).  calendar.timegm
    always treats the input as UTC, which is what we want.
    """
    return calendar.timegm(dt.utctimetuple()) * 1000


class MarketCollector:
    """Fetch OHLCV, funding rate, OI, and exchange netflow from CEX."""

    def __init__(self, exchange: str = "binance", proxies: dict = None):
        self.exchange_name = exchange
        config = {"enableRateLimit": True}
        if proxies:
            config["proxies"] = proxies
        self._api = getattr(ccxt, exchange)(config)

    def fetch_ohlcv(
        self, symbol: str, timeframe: str, since: datetime, until: datetime
    ) -> list[OHLCVRow]:
        since_ms = _to_epoch_ms(since)
        limit = 1000
        all_rows = []

        while since_ms < _to_epoch_ms(until):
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
        since_ms = _to_epoch_ms(since)
        until_ms = _to_epoch_ms(until)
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
        """Fetch OI history with backward pagination.

        Binance's OI hist endpoint rejects startTime beyond ~30 days (code -1130).
        Strategy: first request omits startTime (gets most recent 500 records),
        then paginate backward if we still haven't covered [since, until].
        """
        since_ms = _to_epoch_ms(since)
        until_ms = _to_epoch_ms(until)
        rows: list[DerivativesRow] = []
        limit = 500

        use_generic = bool(self._api.has.get("fetchOpenInterestHistory"))
        market_id = None if use_generic else self._api.market(symbol)["id"]

        # On the first request, omit startTime — Binance returns the most recent
        # `limit` records.  Subsequent pagination uses endTime = earliest_seen - 1.
        end_ms = until_ms
        while end_ms > since_ms:
            if use_generic:
                raw = self._api.fetch_open_interest_history(
                    symbol, timeframe=timeframe, limit=limit,
                    params={"endTime": end_ms},
                )
            else:
                params: dict = {
                    "symbol": market_id,
                    "period": timeframe,
                    "endTime": end_ms,
                    "limit": limit,
                }
                resp = self._api.fapiPublicGetOpenInterestHist(params)
                raw = [{
                    "symbol": symbol,
                    "timestamp": int(e["timestamp"]),
                    "openInterestAmount": e.get("sumOpenInterest"),
                    "openInterestValue": e.get("sumOpenInterestValue"),
                } for e in resp]

            if not raw:
                break

            # Filter to [since, until], accumulate
            page = []
            for entry in raw:
                ts_ms = entry.get("timestamp") or 0
                if ts_ms < since_ms:
                    break
                if ts_ms <= until_ms:
                    page.append(DerivativesRow(
                        timestamp=datetime.utcfromtimestamp(ts_ms / 1000),
                        symbol=entry.get("symbol", symbol),
                        exchange=self.exchange_name,
                        funding_rate=0.0,
                        open_interest=float(entry.get("openInterestAmount") or entry.get("openInterestValue") or 0),
                    ))

            # Prepend: raw is ascending, earliest first
            rows = page + rows

            # Check if we've reached far enough back
            earliest = raw[0].get("timestamp", 0)
            if earliest <= since_ms or len(raw) < limit:
                break
            end_ms = earliest - 1

        return rows
