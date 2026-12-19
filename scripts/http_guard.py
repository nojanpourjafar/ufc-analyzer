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


def refuse(handler):
    """Answer 403 after reading a small unread body, so the reply is not lost to a TCP reset on close."""
    try:
        size = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        size = 0
    if 0 < size <= 512000:
        handler.rfile.read(size)
    handler.send_error(403)
