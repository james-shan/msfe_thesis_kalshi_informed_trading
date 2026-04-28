"""
RSA-based authentication header generation for the Kalshi REST API.

The API expects three headers on every authenticated request:
  KALSHI-ACCESS-KEY        – your API key ID
  KALSHI-ACCESS-TIMESTAMP  – current Unix time in milliseconds (string)
  KALSHI-ACCESS-SIGNATURE  – base64( RSA_PKCS1v15_SHA256( timestamp + METHOD + path ) )
"""

import base64
import time

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.serialization import load_pem_private_key


def make_auth_headers(
    api_key: str,
    private_key_pem: bytes,
    method: str,
    path: str,
) -> dict:
    """Return the three Kalshi auth headers for a single request.

    Args:
        api_key: Kalshi API key ID (UUID string).
        private_key_pem: PEM-encoded RSA private key as bytes.
        method: HTTP method, e.g. "GET".
        path: URL path without query string, e.g. "/trade-api/v2/events".
    """
    ts_ms = str(int(time.time() * 1000))
    message = (ts_ms + method.upper() + path).encode("utf-8")

    key = load_pem_private_key(private_key_pem, password=None)
    signature = key.sign(message, padding.PKCS1v15(), hashes.SHA256())  # type: ignore[arg-type]

    return {
        "KALSHI-ACCESS-KEY": api_key,
        "KALSHI-ACCESS-TIMESTAMP": ts_ms,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode("utf-8"),
    }
