"""
Low-level HTTP client for the Kalshi REST API.

Handles:
  - RSA authentication headers (regenerated per request so timestamps are fresh)
  - Automatic retries with exponential backoff on 429 / 5xx
  - A thin requests.Session with connection-level retries via urllib3
"""

import logging
import time
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .auth import make_auth_headers

logger = logging.getLogger(__name__)

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

# How long to wait between retry attempts (seconds): 1, 2, 4, 8, 16
_BACKOFF_BASE = 1.0
_MAX_ATTEMPTS = 5

# Default minimum gap between outgoing requests (seconds).
# 0.25 s ≈ 4 req/s, well within Kalshi's public rate limit.
_DEFAULT_REQUEST_INTERVAL = 0.25


class KalshiAPIClient:
    """Authenticated HTTP client for the Kalshi Trade API v2.

    Args:
        api_key: Kalshi API key ID.
        private_key_pem: RSA private key in PEM format (bytes).
        base_url: Override the default API base URL.
        request_interval: Minimum seconds between outgoing requests.
            Increase this if you still hit 429s during heavy pagination.
    """

    def __init__(
        self,
        api_key: str,
        private_key_pem: bytes,
        base_url: str = BASE_URL,
        request_interval: float = _DEFAULT_REQUEST_INTERVAL,
    ) -> None:
        self.api_key = api_key
        self.private_key_pem = private_key_pem
        self.base_url = base_url.rstrip("/")
        self._request_interval = request_interval
        self._last_request_at: float = 0.0
        self._session = self._build_session()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_session() -> requests.Session:
        """Session with connection-level retries (network errors only)."""
        session = requests.Session()
        # urllib3 retries handle transient network/connection errors;
        # application-level 429/5xx are handled in get() below.
        retry = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        return session

    def _auth_headers(self, method: str, path: str) -> dict:
        return make_auth_headers(self.api_key, self.private_key_pem, method, path)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        """Perform an authenticated GET request with application-level retry.

        Args:
            path: API path relative to base_url, e.g. "/events".
            params: Optional query-string parameters.

        Returns:
            Parsed JSON response as a dict.

        Raises:
            requests.HTTPError: After all retry attempts are exhausted.
        """
        url = self.base_url + path

        for attempt in range(_MAX_ATTEMPTS):
            # Enforce minimum inter-request spacing before sending.
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self._request_interval:
                time.sleep(self._request_interval - elapsed)

            # Auth headers must be generated *just before* the request so
            # the timestamp is current and the signature remains valid.
            headers = self._auth_headers("GET", path)
            try:
                resp = self._session.get(url, headers=headers, params=params, timeout=30)
                self._last_request_at = time.monotonic()
            except requests.RequestException as exc:
                self._last_request_at = time.monotonic()
                wait = _BACKOFF_BASE * (2 ** attempt)
                logger.warning("Network error (attempt %d/%d): %s – retrying in %.0fs",
                               attempt + 1, _MAX_ATTEMPTS, exc, wait)
                if attempt == _MAX_ATTEMPTS - 1:
                    raise
                time.sleep(wait)
                continue

            if resp.status_code == 429:
                # Respect Retry-After if present, otherwise back off
                retry_after = float(resp.headers.get("Retry-After", _BACKOFF_BASE * (2 ** attempt)))
                logger.warning("Rate limited (attempt %d/%d) – sleeping %.0fs",
                               attempt + 1, _MAX_ATTEMPTS, retry_after)
                time.sleep(retry_after)
                continue

            if resp.status_code >= 500:
                wait = _BACKOFF_BASE * (2 ** attempt)
                logger.warning("Server error %d (attempt %d/%d) – retrying in %.0fs",
                               resp.status_code, attempt + 1, _MAX_ATTEMPTS, wait)
                if attempt == _MAX_ATTEMPTS - 1:
                    resp.raise_for_status()
                time.sleep(wait)
                continue

            resp.raise_for_status()
            return resp.json()

        raise RuntimeError(f"Exhausted {_MAX_ATTEMPTS} attempts for GET {path}")
