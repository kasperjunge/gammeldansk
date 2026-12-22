"""Owner-only access for the pages behind Tailscale serve.

Tailscale serve adds the Tailscale-User-Login header. The board and the
dashboard answer only requests whose header equals the owner's login
(GD_LOGIN) and refuse to start without one.
"""

from __future__ import annotations

HEADER = "Tailscale-User-Login"
WSGI_KEY = "HTTP_TAILSCALE_USER_LOGIN"
DENIED = b"Access restricted to the training owner."


def require(login: str) -> str:
    if not login:
        raise ValueError("Missing Tailscale login (GD_LOGIN)")
    return login
