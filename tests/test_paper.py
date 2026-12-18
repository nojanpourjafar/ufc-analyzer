"""Paper ledger: fees, persistence, P&L, and no way to place a real order."""

import ast
from pathlib import Path

import pytest

from ufc_analyzer import paper
from ufc_analyzer.inplay_replay import fee as replay_fee

R = {"text": "t", "list": "value"}


def test_fee_matches_replay_fee_and_rounds_total_up():
    assert paper.fee(1, 0.2) == replay_fee(0.2) == 0.02
    assert paper.fee(10, 0.5) == 0.18  # 0.07 * 10 * .25 = 0.175, rounded up to the cent
    with pytest.raises(ValueError):
        paper.fee(1, 1.0)


def test_buy_sell_pnl_and_reload(tmp_path):
    led = paper.Ledger(tmp_path, "s1")
    led.trade("buy", "a", 10, 0.40, R, "R1 4:00", 1.0)
    assert led.summary({"a": 0.45})["open"] == pytest.approx(0.5)
    led.trade("sell", "a", 4, 0.50, R, "R1 3:00", 2.0)
    s = paper.Ledger(tmp_path, "s1").summary({"a": 0.45})  # fresh object reads the file
    assert s["positions"][0]["qty"] == 6 and s["positions"][0]["avg"] == pytest.approx(0.40)
    assert s["realized"] == pytest.approx(0.4)
    fees = paper.fee(10, 0.40) + paper.fee(4, 0.50)
    assert s["fees"] == round(fees, 2)
    assert s["pnl"] == pytest.approx(0.4 + 0.3 - round(fees, 2), abs=1e-3)
    assert len(tmp_path.joinpath("s1.jsonl").read_text().splitlines()) == 2


def test_rejects_bad_trades_and_survives_torn_line(tmp_path):
    led = paper.Ledger(tmp_path, "s2")
    for args in [("sell", "a", 1, 0.5), ("buy", "c", 1, 0.5), ("buy", "a", 0, 0.5), ("buy", "a", 1, 1.0)]:
        with pytest.raises(ValueError):
            led.trade(*args, R, "c", 0.0)
    led.trade("buy", "b", 1, 0.3, R, "c", 0.0)
    led.path.write_text(led.path.read_text() + '{"ts": 1, "cl')
    assert len(paper.Ledger(tmp_path, "s2").trades) == 1


def test_no_real_order_path():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "ufc_analyzer/paper.py").read_text())
    imported = {
        n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else n.module.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
    }
    assert not imported & {"urllib", "http", "requests", "socket", "httpx", "ssl", "subprocess"}
    for file in ("ufc_analyzer/paper.py", "scripts/ufc_ringside.py", "dashboard/ringside.js"):
        text = (root / file).read_text().lower()
        assert not any(w in text for w in ("/portfolio/orders", "private_key", "api_key", "authorization"))
    screen = (root / "scripts/ufc_ringside.py").read_text()
    assert screen.count("urlopen(") == 1  # the one read-only GET helper; nothing posts out
