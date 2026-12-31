"""Signed, expiring values for the ``state`` parameter of an OAuth sign-in.

The state comes back through the user's browser, so anyone can edit it. Signing it
means a callback only accepts a sign-in that this app started, for the workspace it
was started for.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

DEFAULT_TTL_SECONDS = 3600


class InvalidStateError(Exception):
    """The state is missing, changed or too old."""


def sign_state(
    payload: dict[str, Any], *, secret: str, ttl_seconds: int = DEFAULT_TTL_SECONDS
) -> str:
    """Return the payload with an expiry and a signature, safe to put in a URL."""
    body = json.dumps({**payload, "exp": int(time.time()) + ttl_seconds}).encode()
    encoded = base64.urlsafe_b64encode(body).decode().rstrip("=")
    return f"{encoded}.{_signature(encoded, secret)}"


def verify_state(state: str, *, secret: str) -> dict[str, Any]:
    """Return the payload of a state made by ``sign_state``.

    Raises:
        InvalidStateError: If it wasn't signed with this secret, or has expired.
    """
    encoded, _, signature = state.partition(".")
    if not hmac.compare_digest(
        signature.encode(), _signature(encoded, secret).encode()
    ):
        raise InvalidStateError("bad signature")

    padding = "=" * (-len(encoded) % 4)
    payload: dict[str, Any] = json.loads(base64.urlsafe_b64decode(encoded + padding))
    if payload["exp"] < time.time():
        raise InvalidStateError("expired")
    return payload


def _signature(encoded: str, secret: str) -> str:
    if not secret:
        raise ValueError("Cannot sign an OAuth state without a secret")
    # The prefix keeps this key's other uses from producing a valid state
    message = f"oauth-state:{encoded}".encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
