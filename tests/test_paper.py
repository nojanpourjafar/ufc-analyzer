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
    with pytest.raises(ValueError, match="invalid contract price or size"):
        paper.fee(1, 1.0)


def test_buy_sell_pnl_and_reload(tmp_path):
    led = paper.Ledger(tmp_path, "s1")
    led.trade("buy", "a", 10, 0.40, R, "R1 4:00", 1.0, ticker="A")
    assert led.summary({"a": 0.45})["open"] == pytest.approx(0.5)
    led.trade("sell", "a", 4, 0.50, R, "R1 3:00", 2.0, ticker="A")
    s = paper.Ledger(tmp_path, "s1").summary({"a": 0.45})  # fresh object reads the file
    assert s["positions"][0]["qty"] == 6 and s["positions"][0]["avg"] == pytest.approx(0.40)
    assert s["realized"] == pytest.approx(0.4)
    fees = paper.fee(10, 0.40) + paper.fee(4, 0.50)
    assert s["fees"] == round(fees, 2)
    assert s["pnl"] == pytest.approx(0.4 + 0.3 - round(fees, 2), abs=1e-3)
    assert len(tmp_path.joinpath("s1.jsonl").read_text().splitlines()) == 2


def test_rejects_bad_trades_and_survives_torn_line(tmp_path):
    led = paper.Ledger(tmp_path, "s2")
    for args, error in [
        (("sell", "a", 1, 0.5), "Not enough contracts to sell"),
        (("buy", "c", 1, 0.5), "Unknown trade"),
        (("buy", "a", 0, 0.5), "Quantity must be 1 to 1000"),
        (("buy", "a", 1, 1.0), "No usable price"),
    ]:
        with pytest.raises(ValueError, match=error):
            led.trade(*args, R, "c", 0.0, ticker="A")
    led.trade("buy", "b", 1, 0.3, R, "c", 0.0, ticker="B")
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


def test_settle_pays_100_or_0_and_is_final(tmp_path):
    led = paper.Ledger(tmp_path, "s3")
    led.trade("buy", "a", 10, 0.40, R, "R1 4:00", 1.0, ticker="A")
    led.trade("buy", "b", 5, 0.30, R, "R1 3:00", 2.0, ticker="B")
    rows = led.settle("R2 0:10", 9.0, payouts={"A": 1.0, "B": 0.0})
    assert [(r["side"], r["price"], r["fee"]) for r in rows] == [("a", 1.0, 0.0), ("b", 0.0, 0.0)]
    s = paper.Ledger(tmp_path, "s3").summary({})  # reload from disk
    assert s["settled"] and not s["positions"] and s["trades"][0]["reason"]["text"].startswith("Official")
    fees = round(paper.fee(10, 0.40) + paper.fee(5, 0.30), 2)
    assert s["pnl"] == pytest.approx(10 * 0.60 - 5 * 0.30 - fees, abs=1e-3)
    assert led.settle("c", 10.0, payouts={"A": 1.0, "B": 0.0}) == []  # nothing open, nothing recorded twice


def test_fork_keeps_previous_session_on_disk(tmp_path):
    led = paper.Ledger(tmp_path, "s4")
    led.trade("buy", "a", 1, 0.5, R, "c", 5.0, ticker="A")
    new = led.fork()
    assert new.session == "s4-r2" and not new.trades
    new.trade("buy", "b", 1, 0.5, R, "c", 1.0, ticker="B")
    assert new.fork().session == "s4-r3"
    assert len(paper.Ledger(tmp_path, "s4").trades) == 1


def test_move_delay_uses_only_quotes_seen_so_far():
    def q(ts, mid):
        return {"ts": ts, "bid": mid - 0.01, "ask": mid + 0.01}

    rows = [q(0, 0.50), q(60, 0.51), q(120, 0.54), q(180, 0.60)]
    assert paper.move_delay(rows, 10, 300, 0.02) == (110.0, None)  # first quote 2c from the 0.50 base
    assert paper.move_delay(rows, 10, 100, 0.02) == (None, "waiting for a price move")  # 120 not seen yet
    assert paper.move_delay(rows, -5, 300, 0.02) == (None, "no price at the mark")
    assert (
        paper.median([110.0, 50.0, 80.0]) == 80.0
        and paper.median([10, 20]) == 15
        and paper.median([]) is None
    )


def test_torn_line_does_not_swallow_the_next_trade_and_a_draw_pays_fifty_cents(tmp_path):
    led = paper.Ledger(tmp_path, "s4")
    led.trade("buy", "a", 10, 0.40, R, "c", 1.0, ticker="A")
    led.path.write_text(led.path.read_text() + '{"ts": 1, "cl')
    led = paper.Ledger(tmp_path, "s4")
    led.trade("buy", "b", 5, 0.30, R, "c", 2.0, ticker="B")
    assert [t["side"] for t in paper.Ledger(tmp_path, "s4").trades] == ["a", "b"]
    rows = led.settle("c", 3.0, payouts={"A": 0.5, "B": 0.5})
    assert [(r["side"], r["price"]) for r in rows] == [("a", 0.5), ("b", 0.5)]


def test_tie_settles_at_fifty_cents_both_sides(tmp_path):
    led = paper.Ledger(tmp_path, "tie")
    led.trade("buy", "a", 10, 0.40, R, "R1", 1.0, ticker="A")
    led.settle("R3", 2.0, payouts={"A": 0.5})
    s = led.summary({})
    assert s["pnl"] == pytest.approx(10 * (0.50 - 0.40) - paper.fee(10, 0.40))


def test_cancelled_fight_settles_at_the_price_kalshi_paid(tmp_path):
    led = paper.Ledger(tmp_path, "fair")
    led.trade("buy", "a", 10, 0.40, R, "R1", 1.0, ticker="A")
    led.settle("R1", 2.0, payouts={"A": 0.47, "B": 0.53})
    s = led.summary({})
    assert s["pnl"] == pytest.approx(10 * (0.47 - 0.40) - paper.fee(10, 0.40))


def test_no_buys_after_settle(tmp_path):
    led = paper.Ledger(tmp_path, "done")
    led.trade("buy", "a", 1, 0.40, R, "R1", 1.0, ticker="A")
    led.settle("R3", 2.0, payouts={"A": 1.0})
    with pytest.raises(ValueError, match="Session is settled"):
        led.trade("buy", "a", 1, 0.40, R, "R3", 3.0, ticker="A")
    assert led.positions() == {}


def test_load_skips_torn_and_malformed_rows(tmp_path):
    good = paper.Ledger(tmp_path, "bad")
    good.trade("buy", "a", 2, 0.40, R, "R1", 1.0, ticker="A")
    with good.path.open("a") as f:
        f.write('{"ts": 1}\n[1]\n{"ts": 1, "action": "buy", "side": "a", "qty": 1, "pri\n')
    led = paper.Ledger(tmp_path, "bad")
    assert len(led.trades) == 1
    assert led.summary({"a": 0.4})["positions"][0]["qty"] == 2


def test_contract_identity_controls_settlement(tmp_path):
    led = paper.Ledger(tmp_path, "market")
    row = led.trade("buy", "a", 2, 0.4, R, "R1", 1, ticker="ELLIOTT")
    assert row["ticker"] == "ELLIOTT"
    led = paper.Ledger(tmp_path, "market")
    assert led.settle("R3", 2, payouts={"CHAIREZ": 0.0}) == []
    (paid,) = led.settle("R3", 3, payouts={"ELLIOTT": 1.0, "CHAIREZ": 0.0})
    assert (paid["ticker"], paid["price"]) == ("ELLIOTT", 1.0)


def test_rejects_session_with_reversed_fighter_order(tmp_path):
    live = paper.Ledger(tmp_path, "shared", matchup=["fight", "Tim Elliott", "Édgar Cháirez"])
    live.trade("buy", "a", 1, 0.4, R, "R1", 1, ticker="ELLIOTT")
    with pytest.raises(ValueError, match="mapping"):
        paper.Ledger(tmp_path, "shared", matchup=["fight", "Edgar Chairez", "Tim Elliott"])


def test_stale_instances_cannot_double_settle_or_oversell(tmp_path):
    led = paper.Ledger(tmp_path, "shared")
    led.trade("buy", "a", 2, 0.4, R, "R1", 1, ticker="A")
    stale = paper.Ledger(tmp_path, "shared")
    led.trade("sell", "a", 1, 0.4, R, "R1", 2, ticker="A")
    with pytest.raises(ValueError, match="Not enough"):
        stale.trade("sell", "a", 2, 0.4, R, "R1", 3, ticker="A")
    assert len(led.settle("R3", 4, payouts={"A": 1.0})) == 1
    assert stale.settle("R3", 5, payouts={"A": 1.0}) == []
    assert paper.Ledger(tmp_path, "shared").positions() == {}


def test_legacy_rows_load_and_duplicate_close_is_ignored(tmp_path):
    buy = '{"action":"buy","side":"a","qty":1,"price":0.4,"fee":0.02,"ts":1}'
    close = '{"action":"settle","side":"a","qty":1,"price":1,"fee":0,"ts":2}'
    (tmp_path / "damaged.jsonl").write_text(f"{buy}\n{close}\n{close}\n")
    led = paper.Ledger(tmp_path, "damaged")
    assert led.positions() == {}
    assert led.summary({})["pnl"] == 0.58


def test_single_contract_fee_at_cent_boundary():
    from decimal import Decimal

    # The exact fee is just above one cent, before rounding intermediate products.
    price = Decimal("0.1726731646460114281008537720")
    assert replay_fee(price) == paper.fee(1, price) == 0.02
    for cents in range(1, 100):
        expected = 0.01 if cents <= 17 or cents >= 83 else 0.02
        assert replay_fee(cents / 100) == paper.fee(1, cents / 100) == expected
