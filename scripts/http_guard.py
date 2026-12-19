"""Request guard shared by the loopback servers: Host, Origin and fetch-site checks."""

import time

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
        connection = handler.connection
        original_timeout = connection.gettimeout()
        deadline = time.monotonic() + 2
        try:
            while size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                connection.settimeout(remaining)
                # read1 does at most one socket read per deadline check.
                chunk = handler.rfile.read1(size)
                if not chunk:
                    break
                size -= len(chunk)
        except TimeoutError:
            pass
        finally:
            connection.settimeout(original_timeout)
    handler.send_error(403)
