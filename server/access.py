"""Who may open a call or read the metrics."""

from __future__ import annotations

import ipaddress
import secrets
from urllib.parse import urlsplit

from pydantic import SecretStr

from server.config import Settings


class OpenAccessError(RuntimeError):
    """The server would accept calls from the network without a token."""


def token_matches(expected: SecretStr | None, given: str) -> bool:
    """Constant-time compare. With no token configured, every caller matches."""
    if expected is None:
        return True
    return secrets.compare_digest(expected.get_secret_value().encode(), given.encode())


def bearer_matches(expected: SecretStr | None, header: str) -> bool:
    scheme, _, value = header.partition(" ")
    if expected is None:
        return True
    return scheme.lower() == "bearer" and token_matches(expected, value.strip())


def origin_allowed(origin: str | None, host: str | None, allowed: frozenset[str]) -> bool:
    """Browsers send Origin, and any page can open a socket to any server.

    The page this server serves has the same host. Other sites must be listed.
    A client that is not a browser sends no Origin, and still needs the token.
    """
    if origin is None:
        return True
    if origin.rstrip("/").lower() in allowed:
        return True
    return host is not None and urlsplit(origin).netloc.lower() == host.lower()


def check_bind(settings: Settings) -> None:
    """Refuse to listen on the network without a token, unless told to."""
    if settings.access_token is not None or settings.allow_open_access:
        return
    if _is_loopback(settings.http_host):
        return
    raise OpenAccessError(
        f"TURNWISE_HTTP_HOST={settings.http_host} accepts calls from the network, but "
        "TURNWISE_ACCESS_TOKEN is empty. Set a token, or set TURNWISE_ALLOW_OPEN_ACCESS=true "
        "if something in front of this server checks callers."
    )


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
