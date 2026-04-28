"""
kalshi_data – Kalshi research data pipeline.

Usage
-----
    from kalshi_data import KalshiAPIClient, KalshiClient, list_events, download_many_events
    from kalshi_python_sync import Configuration

    # For event discovery
    rest_client = KalshiAPIClient(api_key=API_KEY, private_key_pem=PRIVATE_KEY_PEM)
    events = list_events(rest_client)
    seed_df = sample_events_by_category(events, n=10)

    # For trade download
    config = Configuration(host="https://api.elections.kalshi.com/trade-api/v2")
    config.api_key_id = API_KEY
    config.private_key_pem = PRIVATE_KEY_PEM
    kalshi_client = KalshiClient(config)
    download_many_events(kalshi_client, seed_df["event_ticker"].tolist())
"""

from kalshi_python_sync import KalshiClient

from .client import KalshiAPIClient
from .pipeline import (
    build_events_metadata,
    build_markets_metadata,
    download_event_trades,
    download_many_events,
    download_trades,
    list_events,
    list_markets,
)

__all__ = [
    "KalshiAPIClient",
    "KalshiClient",
    "list_events",
    "list_markets",
    "download_trades",
    "download_event_trades",
    "download_many_events",
    "build_events_metadata",
    "build_markets_metadata",
]
