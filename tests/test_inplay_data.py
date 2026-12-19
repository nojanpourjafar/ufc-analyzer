"""Offline tests for candle normalization and the response archive."""

import sqlite3
from email.utils import formatdate
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from ufc_analyzer import inplay_data as feed


@pytest.fixture
def archive(tmp_path, monkeypatch):
    connection = sqlite3.connect(":memory:")
    with monkeypatch.context() as setup:
        setup.setattr(feed, "ROOT", tmp_path)
        setup.setattr(feed.sqlite3, "connect", lambda *args, **kwargs: connection)
        feed.db()
    monkeypatch.setattr(feed.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 1024**3))
    yield connection
    connection.close()


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"yes_ask": {"close": 42}}, (None, 0.42, 0)),
        ({"yes_bid": {"close": 38}, "yes_ask": None}, (0.38, None, 0)),
        ({"yes_bid": None, "yes_ask": {"close": None}}, (None, None, 0)),
        (
            {
                "yes_bid": {"close_dollars": "0.0000", "close": 38},
                "yes_ask": {"close_dollars": None, "close": "0.4250"},
                "volume_fp": "12.50",
                "volume": 10,
            },
            (0.0, 0.425, 12.5),
        ),
    ],
)
def test_candle_normalizes_available_quotes(fields, expected):
    assert feed.candle({"end_period_ts": "60", **fields}) == (60, *expected)


def test_get_hits_ordinary_cache_with_query_parameters(archive, monkeypatch):
    url = "https://example.invalid/markets"
    payload = b'{"items": []}'
    archive.execute("insert into responses values (?, ?, ?)", (url + "?ticker=A+B", 1, payload))
    urlopen = Mock(side_effect=AssertionError("cache hit made a request"))
    sleep = Mock(side_effect=AssertionError("cache hit slept"))
    monkeypatch.setattr(feed, "urlopen", urlopen)
    monkeypatch.setattr(feed.time, "sleep", sleep)

    assert feed.get(archive, url, ticker="A B") == payload
    urlopen.assert_not_called()
    sleep.assert_not_called()


def test_get_refetches_empty_cached_plays(archive, monkeypatch):
    url = "https://example.invalid/plays"
    page_url = url + "?page=1"
    archive.execute("insert into responses values (?, ?, ?)", (page_url, 1, b'{"items": []}'))
    payload = b'{"items": [{"id": "1"}]}'
    urlopen = Mock(return_value=BytesIO(payload))
    monkeypatch.setattr(feed, "urlopen", urlopen)
    monkeypatch.setattr(feed.time, "sleep", Mock())

    assert feed.get(archive, url, page=1) == payload
    assert archive.execute("select url, payload from responses").fetchall() == [(page_url, payload)]
    assert feed.get(archive, url, page=1) == payload
    urlopen.assert_called_once()
    assert urlopen.call_args.args[0].full_url == page_url


@pytest.mark.parametrize("retry_after", ["3600", formatdate(3600, usegmt=True)], ids=["seconds", "http-date"])
def test_get_clamps_retry_after(archive, monkeypatch, retry_after):
    url = "https://example.invalid/markets"
    rate_limit = HTTPError(url, 429, "limited", {"Retry-After": retry_after}, None)
    urlopen = Mock(side_effect=[rate_limit, BytesIO(b"{}")])
    sleeps = []
    monkeypatch.setattr(feed, "urlopen", urlopen)
    monkeypatch.setattr(feed.time, "sleep", sleeps.append)
    monkeypatch.setattr(feed.time, "time", lambda: 0)

    assert feed.get(archive, url) == b"{}"
    assert urlopen.call_count == 2
    assert sleeps == [0.16, 120, 0.16]
