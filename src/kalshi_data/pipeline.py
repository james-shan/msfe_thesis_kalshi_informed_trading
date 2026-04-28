"""
High-level Kalshi research data pipeline.

Public functions
----------------
list_events(client)                       -> list[dict]
sample_events_by_category(events, n)      -> pd.DataFrame
list_markets(event_ticker)                -> list[str]
download_trades(client, market_ticker)    -> pd.DataFrame
download_event_trades(client, event_ticker, out_dir, force) -> pd.DataFrame | None
download_many_events(client, event_list, out_dir, force)    -> dict[str, str]
build_events_metadata(cache_path, out_path, exclude_categories) -> pd.DataFrame
build_markets_metadata(cache_path, out_path, event_tickers)     -> pd.DataFrame
"""

import datetime
import json
import logging
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, TypeVar

import ijson
import pandas as pd
import requests
from kalshi_python_sync import KalshiClient
from kalshi_python_sync.exceptions import ApiException
from tqdm import tqdm

from .client import KalshiAPIClient

logger = logging.getLogger(__name__)

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

_MAX_RETRIES = 6          # attempts before giving up (1 + 5 retries)
_BACKOFF_BASE = 1.0       # seconds; wait = base * 2^attempt → 1,2,4,8,16,32 s

T = TypeVar("T")


def _call_with_retry(fn: Callable[[], T]) -> T:
    """Call *fn* and retry up to _MAX_RETRIES times on HTTP 429.

    Respects the Retry-After header when present.  All other exceptions
    propagate immediately.
    """
    for attempt in range(_MAX_RETRIES):
        try:
            return fn()
        except ApiException as exc:
            if exc.status != 429 or attempt == _MAX_RETRIES - 1:
                raise
            retry_after = _BACKOFF_BASE * (2 ** attempt)
            if exc.headers and "Retry-After" in exc.headers:
                retry_after = float(exc.headers["Retry-After"])
            logger.warning(
                "429 rate limit (attempt %d/%d) – sleeping %.0fs",
                attempt + 1, _MAX_RETRIES, retry_after,
            )
            time.sleep(retry_after)
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 429 or attempt == _MAX_RETRIES - 1:
                raise
            retry_after = _BACKOFF_BASE * (2 ** attempt)
            if "Retry-After" in exc.response.headers:
                retry_after = float(exc.response.headers["Retry-After"])
            logger.warning(
                "429 rate limit (attempt %d/%d) – sleeping %.0fs",
                attempt + 1, _MAX_RETRIES, retry_after,
            )
            time.sleep(retry_after)
    raise RuntimeError("Exhausted retries")  # unreachable but satisfies type checker

# Columns returned in each per-event parquet file
_TRADE_COLUMNS = [
    "ts",
    "event_ticker",
    "market_ticker",
    "yes_price",
    "no_price",
    "price",
    "size",
    "side",
    "trade_id",
]


# ---------------------------------------------------------------------------
# Event discovery
# ---------------------------------------------------------------------------


def list_events(
    client: KalshiAPIClient,
    status: Optional[str] = None,
    page_limit: Optional[int] = None,
    cache_path: Optional[str] = None,
    max_age_hours: float = 24.0,
) -> List[dict]:
    """Fetch events from the Kalshi API (handles cursor pagination).

    Results are cached to a JSON file when *cache_path* is given.  On
    subsequent calls the cache is returned immediately if it is younger than
    *max_age_hours*, skipping the API entirely.  Pass ``max_age_hours=0`` to
    force a fresh fetch while still saving the result.

    Args:
        client: Authenticated API client.
        status: Optional filter, e.g. "open", "closed", "settled".
            Without a filter the full event history (thousands of events,
            hundreds of pages) is fetched, which can take several minutes.
        page_limit: Stop after this many pages (useful for quick exploration).
            Each page returns up to 200 events.
        cache_path: Path to a JSON file used as a local cache.
        max_age_hours: Maximum age of the cache before it is considered stale.

    Returns:
        List of raw event dicts as returned by the API.
    """
    # --- cache read ---
    if cache_path:
        p = Path(cache_path)
        if p.exists() and max_age_hours > 0:
            age_hours = (time.time() - p.stat().st_mtime) / 3600
            if age_hours < max_age_hours:
                logger.info(
                    "Loading events from cache %s (%.1f h old, max %.1f h)",
                    p, age_hours, max_age_hours,
                )
                return json.loads(p.read_text())

    # --- API fetch ---
    events: List[dict] = []
    cursor: Optional[str] = None
    page = 0

    while True:
        params: dict = {"limit": 200, "with_nested_markets": True}
        if status:
            params["status"] = status
        if cursor:
            params["cursor"] = cursor

        data = client.get("/events", params=params)
        batch: List[dict] = data.get("events", [])
        events.extend(batch)
        page += 1

        if page % 10 == 0:
            logger.info("list_events: fetched %d events so far (page %d)…", len(events), page)

        cursor = data.get("cursor") or None
        if not cursor or not batch:
            break
        if page_limit is not None and page >= page_limit:
            logger.info("list_events: stopping at page_limit=%d (%d events)", page_limit, len(events))
            break

    logger.info("Discovered %d events total across %d page(s)", len(events), page)

    # --- cache write ---
    if cache_path:
        p = Path(cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(events))
        logger.info("Cached %d events → %s", len(events), p)

    return events

# ---------------------------------------------------------------------------
# Market listing
# ---------------------------------------------------------------------------


def list_markets(event_ticker: str) -> List[str]:
    """Return all market tickers that belong to an event.

    Copied directly from api_access.ipynb (list_event_tickers).

    Args:
        event_ticker: The event ticker, e.g. "KXWOHOCKEY-WOMEN26CGOLD".

    Returns:
        List of market ticker strings.
    """
    tickers: List[str] = []
    cursor = None
    while True:
        params = {"event_ticker": event_ticker, "limit": 1000}
        if cursor:
            params["cursor"] = cursor

        def _fetch_markets_page():
            r = requests.get(f"{BASE_URL}/markets", params=params, timeout=30)
            r.raise_for_status()
            return r.json()

        data = _call_with_retry(_fetch_markets_page)

        for m in data.get("markets", []):
            tickers.append(m["ticker"])

        cursor = data.get("cursor")
        if not cursor:
            break
    return tickers


# ---------------------------------------------------------------------------
# Trade download (single market)
# ---------------------------------------------------------------------------


def download_trades(client: KalshiClient, market_ticker: str) -> pd.DataFrame:
    """Download the complete trade history for a single market.

    Copied directly from api_access.ipynb.

    Args:
        client: KalshiClient from kalshi_python_sync.
        market_ticker: The market ticker, e.g. "KXWOHOCKEY-WOMEN26CGOLD-USA".

    Returns:
        DataFrame with raw trade fields.  Empty DataFrame if no trades exist.
    """
    rows = []
    cursor = None
    while True:
        resp = _call_with_retry(lambda: client.get_trades(
            ticker=market_ticker,
            limit=1000,
            cursor=cursor,
        ))

        for t in resp.trades:
            rows.append({
                "ts": t.created_time,
                "market_ticker": t.ticker,
                "yes_price": getattr(t, "yes_price", None),
                "no_price": getattr(t, "no_price", None),
                "price": getattr(t, "price", None),
                "size": t.count,
                "side": t.taker_side,
                "trade_id": t.trade_id,
            })

        cursor = resp.cursor
        if not cursor:
            break
        time.sleep(0.02)

    if not rows:
        return pd.DataFrame(columns=list(_TRADE_COLUMNS))

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


# ---------------------------------------------------------------------------
# Event-level download (all markets → one file)
# ---------------------------------------------------------------------------


def download_event_trades(
    client: KalshiClient,
    event_ticker: str,
    out_dir: str = "data/trades",
    category: Optional[str] = None,
    force: bool = False,
) -> Optional[pd.DataFrame]:
    """Download ALL trades for every market under an event and save to parquet.

    Output path: ``{out_dir}/{category}/{event_ticker}.parquet`` when a category
    is supplied, otherwise ``{out_dir}/{event_ticker}.parquet``.

    If the file already exists and *force* is False the download is skipped and
    the existing file is returned instead.

    Args:
        client: Authenticated API client.
        event_ticker: The event ticker.
        out_dir: Root directory where parquet files are written.
        category: Optional category name used as a subfolder (e.g. "sports").
        force: Re-download even if the file already exists.

    Returns:
        Combined DataFrame of all trades, or None if no trades were found.
    """
    subfolder = Path(out_dir) / category if category else Path(out_dir)
    out_path = subfolder / f"{event_ticker}.parquet"

    if out_path.exists() and not force:
        #logger.info("Skipping %s – file already exists at %s", event_ticker, out_path)
        # Return an empty (non-None) DataFrame as a cheap sentinel so the caller
        # can mark the event "ok" without reading the whole parquet from disk.
        return pd.DataFrame()

    markets = list_markets(event_ticker)
    if not markets:
        logger.warning("No markets found for event %s", event_ticker)
        return None

    dfs: List[pd.DataFrame] = []
    for ticker in tqdm(markets, desc=event_ticker, leave=False, unit="market"):
        try:
            df = download_trades(client, ticker)
            if not df.empty:
                dfs.append(df)
        except Exception as exc:
            logger.error("Failed to fetch trades for market %s: %s", ticker, exc)

    if not dfs:
        logger.warning("No trades found for event %s", event_ticker)
        return None

    combined = (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates("trade_id")
        .assign(event_ticker=event_ticker)
        .loc[:, _TRADE_COLUMNS]
        .sort_values("ts")
        .reset_index(drop=True)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_path, index=False)
    # logger.info(
    #     "Saved %d trades for %s → %s",
    #     len(combined),
    #     event_ticker,
    #     out_path,
    # )
    return combined


# ---------------------------------------------------------------------------
# Batch download
# ---------------------------------------------------------------------------


def download_many_events(
    client: KalshiClient,
    event_list: List[str],
    out_dir: str = "data/trades",
    categories: Optional[Dict[str, str]] = None,
    force: bool = False,
) -> Dict[str, str]:
    """Download trade histories for a list of event tickers.

    Each event is saved to parquet immediately after its download completes
    and the DataFrame is discarded from memory, so this is safe to run over
    very large event lists without exhausting RAM.

    Args:
        client: Authenticated API client.
        event_list: List of event tickers.
        out_dir: Root directory where parquet files are written.
        categories: Optional dict mapping event_ticker → category string.
            When supplied, files are saved to ``{out_dir}/{category}/``.
            Build from seed_df with: dict(zip(seed_df.event_ticker, seed_df.category))
        force: Re-download files that already exist.

    Returns:
        Mapping of event_ticker → status string: "ok", "no_trades", or "error".
    """
    results: Dict[str, str] = {}
    n_ok = n_empty = n_err = 0

    for event_ticker in tqdm(event_list, desc="Events", unit="event"):
        category = (categories or {}).get(event_ticker)
        try:
            df = download_event_trades(
                client,
                event_ticker,
                out_dir=out_dir,
                category=category,
                force=force,
            )
            if df is not None:
                results[event_ticker] = "ok"
                n_ok += 1
            else:
                results[event_ticker] = "no_trades"
                n_empty += 1
        except Exception as exc:
            logger.error("Failed to download event %s: %s", event_ticker, exc)
            results[event_ticker] = "error"
            n_err += 1
        finally:
            # Explicitly drop the reference so the GC can free memory now,
            # rather than accumulating all DataFrames for the entire run.
            df = None  # noqa: F841

    logger.info(
        "Completed %d/%d events – ok=%d  no_trades=%d  errors=%d",
        n_ok + n_empty, len(event_list), n_ok, n_empty, n_err,
    )
    return results


# ---------------------------------------------------------------------------
# Events metadata builder
# ---------------------------------------------------------------------------


def build_events_metadata(
    cache_path: str = "data/events_cache_settled.json",
    out_path: str = "data/events_metadata.csv",
    exclude_categories: Optional[List[str]] = None,
    min_volume: Optional[float] = None,
) -> pd.DataFrame:
    """Build events_metadata.csv by streaming the settled events cache.

    Uses ``ijson`` to iterate one event at a time, so RAM usage is constant
    regardless of how large the cache file is.

    Event-level fields recorded
        ``event_ticker``          – unique event identifier (primary key)
        ``series_ticker``         – parent series ticker
        ``category``              – category (lowercased)
        ``title``                 – event title
        ``sub_title``             – event sub-title / description
        ``mutually_exclusive``    – whether exactly one market can resolve Yes
        ``collateral_return_type``– how collateral is returned on resolution
        ``strike_period``         – strike period label (if any)
        ``last_updated_ts``       – timestamp of last API update

    Aggregated across all nested markets
        ``num_markets``           – number of markets in the event
        ``total_volume_fp``       – sum of ``volume_fp`` across all markets
        ``total_open_interest_fp``– sum of ``open_interest_fp`` across all markets
        ``earliest_open_time``    – earliest ``open_time`` among all markets
        ``latest_close_time``     – latest ``close_time`` among all markets
        ``latest_expiration_time``– latest ``expiration_time`` among all markets
        ``num_resolved_yes``      – count of markets that resolved Yes
        ``num_resolved_no``       – count of markets that resolved No

    Args:
        cache_path: Path to the settled-events cache JSON (can be very large).
        out_path: Destination path for the output CSV.
        exclude_categories: Category names to skip (case-insensitive),
            e.g. ``["crypto"]``.
        min_volume: If set, only events whose ``total_volume_fp`` is greater
            than or equal to this threshold are written to the output.
            e.g. ``100_000`` to keep only high-volume events.

    Returns:
        DataFrame that was written to *out_path*.
    """
    excluded = {c.lower().strip() for c in (exclude_categories or [])}

    _COLUMNS = [
        "event_ticker", "series_ticker", "category", "title", "sub_title",
        "mutually_exclusive", "collateral_return_type", "strike_period",
        "last_updated_ts",
        "num_markets", "total_volume_fp", "total_open_interest_fp",
        "earliest_open_time", "latest_close_time", "latest_expiration_time",
        "num_resolved_yes", "num_resolved_no",
    ]

    logger.info("build_events_metadata: streaming %s …", cache_path)

    rows = []
    with open(cache_path, "rb") as f:
        for event in tqdm(ijson.items(f, "item"), desc="events", unit="event"):
            category = (event.get("category") or "unknown").lower().strip()
            if category in excluded:
                continue

            markets = event.get("markets", [])

            total_vol = sum(float(m.get("volume_fp") or 0) for m in markets)
            total_oi  = sum(float(m.get("open_interest_fp") or 0) for m in markets)

            open_times  = [m["open_time"]        for m in markets if m.get("open_time")]
            close_times = [m["close_time"]        for m in markets if m.get("close_time")]
            exp_times   = [m["expiration_time"]   for m in markets if m.get("expiration_time")]

            results = [m.get("result", "") for m in markets]

            if min_volume is not None and total_vol < min_volume:
                continue

            rows.append({
                "event_ticker":           event.get("event_ticker", ""),
                "series_ticker":          event.get("series_ticker", ""),
                "category":               category,
                "title":                  event.get("title", ""),
                "sub_title":              event.get("sub_title", ""),
                "mutually_exclusive":     event.get("mutually_exclusive", ""),
                "collateral_return_type": event.get("collateral_return_type", ""),
                "strike_period":          event.get("strike_period", ""),
                "last_updated_ts":        event.get("last_updated_ts", ""),
                "num_markets":            len(markets),
                "total_volume_fp":        total_vol,
                "total_open_interest_fp": total_oi,
                "earliest_open_time":     min(open_times)  if open_times  else None,
                "latest_close_time":      max(close_times) if close_times else None,
                "latest_expiration_time": max(exp_times)   if exp_times   else None,
                "num_resolved_yes":       sum(1 for r in results if r == "yes"),
                "num_resolved_no":        sum(1 for r in results if r == "no"),
            })

    meta_df = pd.DataFrame(rows, columns=_COLUMNS)

    for col in ("earliest_open_time", "latest_close_time", "latest_expiration_time", "last_updated_ts"):
        meta_df[col] = pd.to_datetime(meta_df[col], utc=True, errors="coerce")

    for col in ("total_volume_fp", "total_open_interest_fp"):
        meta_df[col] = pd.to_numeric(meta_df[col], errors="coerce")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_df.to_csv(out, index=False)

    logger.info(
        "build_events_metadata: %d events across %d categories → %s",
        len(meta_df), meta_df["category"].nunique(), out,
    )
    return meta_df


# ---------------------------------------------------------------------------
# Market-level metadata builder
# ---------------------------------------------------------------------------

# Fields extracted verbatim (scalar) from each market object.
_MARKET_SCALAR_FIELDS = [
    "ticker",
    "event_ticker",
    "title",
    "subtitle",
    "yes_sub_title",
    "no_sub_title",
    "market_type",
    "strike_type",
    "status",
    "result",
    "expiration_value",
    "settlement_value",
    "settlement_value_dollars",
    "open_time",
    "close_time",
    "expiration_time",
    "expected_expiration_time",
    "open_interest_fp",
    "volume_fp",
    "volume_24h_fp",
    "rules_primary",
    "rules_secondary",
    "early_close_condition",
    "can_close_early",
    "fractional_trading_enabled",
    "tick_size",
    "notional_value_dollars",
    "response_price_units",
]


def build_markets_metadata(
    cache_path: str = "data/events_cache_settled.json",
    out_path: str = "data/markets_metadata.csv",
    event_tickers: Optional[Set[str]] = None,
) -> pd.DataFrame:
    """Build market-level metadata from the settled events cache.

    The cache JSON can be very large (10+ GB).  This function streams it with
    ``ijson`` so only one event at a time is held in memory, keeping RAM usage
    near-constant regardless of file size.

    For each market the following fields are extracted:

    Identifiers
        ``ticker``                – unique market ticker (primary key)
        ``event_ticker``          – parent event ticker

    Descriptions
        ``title``                 – market title (usually same as event title)
        ``subtitle``              – market subtitle (free-text description)
        ``yes_sub_title``         – label for the "Yes" outcome
        ``no_sub_title``          – label for the "No" outcome
        ``rules_primary``         – primary resolution rules
        ``rules_secondary``       – secondary / supplemental rules
        ``early_close_condition`` – text condition triggering early close
        ``custom_strike``         – JSON-encoded dict for custom strike details
                                   (e.g. ``{"Company": "Stripe"}``); empty string
                                   when not present

    Contract structure
        ``market_type``           – "binary" (or other types)
        ``strike_type``           – "custom", "greater", etc.
        ``can_close_early``       – whether early close is possible
        ``fractional_trading_enabled``
        ``tick_size``             – minimum price increment (cents)
        ``notional_value_dollars``– notional value per contract
        ``response_price_units``  – "usd_cent" etc.

    Timing
        ``open_time``             – when the market opened for trading
        ``close_time``            – when the market actually closed
        ``expiration_time``       – scheduled expiration time
        ``expected_expiration_time``

    Settlement / result
        ``status``                – "finalized", etc.
        ``result``                – "yes" / "no" (empty if unresolved)
        ``expiration_value``      – "Yes" / "No" (the resolved outcome label)
        ``settlement_value``      – settlement price in cents (100 = Yes, 0 = No)
        ``settlement_value_dollars``

    Volume / liquidity
        ``volume_fp``             – total contracts traded (fractional-precision)
        ``volume_24h_fp``         – contracts traded in the last 24 h
        ``open_interest_fp``      – open interest at cache time

    Args:
        cache_path: Path to the settled-events cache JSON (can be very large).
            Produced by :func:`list_events` with ``with_nested_markets=True``.
        out_path: Destination path for the output CSV.
        event_tickers: Optional set of event tickers to include.  When supplied,
            only markets whose ``event_ticker`` is in this set are written.
            Pass ``None`` (default) to include every market in the cache.

    Returns:
        DataFrame that was written to *out_path*.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    columns = _MARKET_SCALAR_FIELDS + ["custom_strike"]
    rows: List[dict] = []

    logger.info("build_markets_metadata: streaming %s …", cache_path)

    with open(cache_path, "rb") as f:
        for event in tqdm(ijson.items(f, "item"), desc="events", unit="event"):
            if event_tickers is not None:
                if event.get("event_ticker") not in event_tickers:
                    continue

            for market in event.get("markets", []):
                row: dict = {field: market.get(field, "") for field in _MARKET_SCALAR_FIELDS}

                # Serialise the custom_strike dict to a compact JSON string so
                # it fits cleanly in a CSV cell; use empty string when absent.
                cs = market.get("custom_strike")
                row["custom_strike"] = json.dumps(cs, separators=(",", ":")) if cs else ""

                rows.append(row)

    meta_df = pd.DataFrame(rows, columns=columns)

    # Parse timestamps for readability (keep as strings in CSV for portability)
    for col in ("open_time", "close_time", "expiration_time", "expected_expiration_time"):
        meta_df[col] = pd.to_datetime(meta_df[col], utc=True, errors="coerce")

    meta_df["volume_fp"] = pd.to_numeric(meta_df["volume_fp"], errors="coerce")
    meta_df["volume_24h_fp"] = pd.to_numeric(meta_df["volume_24h_fp"], errors="coerce")
    meta_df["open_interest_fp"] = pd.to_numeric(meta_df["open_interest_fp"], errors="coerce")
    meta_df["settlement_value"] = pd.to_numeric(meta_df["settlement_value"], errors="coerce")

    meta_df.to_csv(out, index=False)

    logger.info(
        "build_markets_metadata: %d markets from %d events → %s",
        len(meta_df),
        meta_df["event_ticker"].nunique(),
        out,
    )
    return meta_df
