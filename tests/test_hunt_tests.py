"""Settlement edge cases that the main paper tests leave unchecked."""

import pytest

from ufc_analyzer import paper

R = {"text": "t", "list": "value"}


def test_tie_settles_every_contract_at_fifty_cents(tmp_path):
    led = paper.Ledger(tmp_path, "tie")
    led.trade("buy", "a", 10, 0.40, R, "R1", 1.0, ticker="A")
    led.trade("buy", "b", 10, 0.55, R, "R1", 2.0, ticker="B")
    rows = led.settle("end", 9.0, payouts={"A": 0.5, "B": 0.5})
    assert [(r["ticker"], r["price"], r["fee"]) for r in rows] == [("A", 0.5, 0.0), ("B", 0.5, 0.0)]
    s = paper.Ledger(tmp_path, "tie").summary({})
    fees = round(paper.fee(10, 0.40) + paper.fee(10, 0.55), 2)
    assert s["pnl"] == pytest.approx(10 * 0.10 - 10 * 0.05 - fees, abs=1e-3)


@pytest.mark.parametrize("payout", [1.5, -0.1, None])
def test_bad_or_missing_payout_leaves_position_open(tmp_path, payout):
    led = paper.Ledger(tmp_path, "open")
    led.trade("buy", "a", 3, 0.40, R, "R1", 1.0, ticker="A")
    assert led.settle("end", 9.0, payouts={"A": payout}) == []
    assert led.settle("end", 9.0, payouts={"Z": 1.0}) == []
    assert paper.Ledger(tmp_path, "open").summary({"a": 0.4})["positions"][0]["qty"] == 3


def test_settle_only_closes_the_contracts_with_a_payout(tmp_path):
    led = paper.Ledger(tmp_path, "part")
    led.trade("buy", "a", 2, 0.40, R, "R1", 1.0, ticker="A")
    led.trade("buy", "b", 2, 0.60, R, "R1", 2.0, ticker="B")
    assert [r["ticker"] for r in led.settle("end", 9.0, payouts={"A": 1.0})] == ["A"]
    left = paper.Ledger(tmp_path, "part").summary({"b": 0.6})["positions"]
    assert [(p["side"], p["qty"]) for p in left] == [("b", 2)]
