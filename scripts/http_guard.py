"""Request guard shared by the loopback servers: Host, Origin and fetch-site checks."""

LOOPBACK = ("127.0.0.1", "localhost", "[::1]")


def refused(headers, port, post):
    """True when a request must not be served: foreign Host, foreign Origin or cross-site fetch."""
    host = headers.get("Host")
    if host not in {f"{name}:{port}" for name in LOOPBACK}:
        return True
    origin = headers.get("Origin")
    if origin is None and post or origin not in (None, "http://" + host):
        return True
    return headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none")
