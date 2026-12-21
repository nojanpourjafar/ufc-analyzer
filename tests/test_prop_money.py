"""Seeded randomized properties for the paper ledger, the replay fills and the backtest money maths."""

import random
from decimal import ROUND_CEILING, Decimal

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import inplay_replay, paper
from ufc_analyzer.market import attach_odds, paper_bets

SEEDS = range(20)


def cents(x):
    return Decimal(str(x)) * 100


def ledger(tmp_path, seed, **kw):
    return paper.Ledger(tmp_path, f"s{seed}", **kw)


def buy(led, side, qty, price, t=0.0, ticker="T"):
    return led.trade("buy", side, qty, price, {}, "R1", t, ticker=ticker)


def sell(led, side, qty, price, t=0.0, ticker="T", **kw):
    return led.trade("sell", side, qty, price, {}, "R1", t, ticker=ticker, **kw)


@pytest.mark.parametrize("seed", SEEDS)
def test_fee_bounds_and_rounding(seed):
    rng = random.Random(seed)
    for _ in range(100):
        qty, c = rng.randint(1, 1000), rng.randint(1, 99)
        f = paper.fee(qty, c / 100)
        exact = Decimal("0.07") * qty * Decimal(c) / 100 * (100 - Decimal(c)) / 100
        assert f >= 0
        assert cents(f) == cents(f).to_integral_value()  # whole cents
        assert exact <= Decimal(str(f)) < exact + Decimal("0.01")  # rounded up, never by more than a cent
        assert Decimal(str(f)) <= (Decimal("0.0175") * qty).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    for bad in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            paper.fee(1, bad)


@pytest.mark.parametrize("seed", SEEDS)
def test_round_trip_at_same_price_loses_only_fees(tmp_path, seed):
    rng = random.Random(seed)
    led = ledger(tmp_path, seed)
    fees = Decimal(0)
    for i in range(10):
        qty, price = rng.randint(1, 300), rng.randint(1, 99) / 100
        fees += Decimal(str(buy(led, "a", qty, price, i)["fee"]))
        part = rng.randint(1, qty)
        fees += Decimal(str(sell(led, "a", part, price, i)["fee"]))
        s = led.summary({"a": price})
        held = led.positions().get("a", {"qty": 0})["qty"]
        assert s["open"] == pytest.approx(0, abs=1e-6)  # marked at the fill price: no paper gain
        sell(led, "a", held, price, i) if held else None
    s = led.summary({"a": 0.5})
    fees = sum(Decimal(str(t["fee"])) for t in led.trades)
    assert s["fees"] == float(fees)
    assert s["pnl"] == float(-fees)
    assert not s["positions"]


@pytest.mark.parametrize("seed", SEEDS)
def test_pnl_is_whole_cents_after_thousands_of_trades(tmp_path, seed):
    rng = random.Random(seed)
    led = ledger(tmp_path, seed)
    exact = Decimal(0)  # cash flow in dollars, summed exactly
    held = {}
    for i in range(150):
        side = rng.choice("ab")
        price = rng.randint(1, 99) / 100
        if held.get(side) and rng.random() < 0.5:
            qty = rng.randint(1, min(1000, held[side]))
            exact += Decimal(str(sell(led, side, qty, price, i)["fee"])).copy_negate() + qty * Decimal(
                str(price)
            )
            held[side] -= qty
        else:
            qty = rng.randint(1, 1000)
            exact -= Decimal(str(buy(led, side, qty, price, i)["fee"])) + qty * Decimal(str(price))
            held[side] = held.get(side, 0) + qty
    for side, qty in held.items():
        if qty:
            exact += Decimal(
                str(sell(led, side, qty, 0.5, 999, sell_all=True)["fee"])
            ).copy_negate() + qty * Decimal("0.5")
    s = led.summary({})
    assert not s["positions"]
    assert cents(s["pnl"]) == cents(s["pnl"]).to_integral_value()  # no float drift below a cent
    assert Decimal(str(s["pnl"])) == exact


@pytest.mark.parametrize("seed", SEEDS)
def test_settlement_pays_winner_100_loser_0_scalar_50_once(tmp_path, seed):
    rng = random.Random(seed)
    led = ledger(tmp_path, seed)
    payouts, cost = {}, Decimal(0)
    for n in range(rng.randint(1, 4)):
        ticker = f"K{n}"
        payouts[ticker] = rng.choice([1.0, 0.0, 0.5])
        qty, price = rng.randint(1, 500), rng.randint(1, 99) / 100
        buy(led, "a" if n % 2 else "b", qty, price, n, ticker=ticker)
        cost += Decimal(str(price)) * qty
    rows = led.settle("R3 0:00", 100.0, payouts=payouts)
    assert {r["ticker"]: r["price"] for r in rows} == payouts
    assert all(r["fee"] == 0 for r in rows)
    got = sum(Decimal(str(r["price"])) * r["qty"] for r in rows)
    s = led.summary({})
    fees = Decimal(str(s["fees"]))
    assert s["settled"] and not s["positions"]
    assert Decimal(str(s["pnl"])) == got - cost - fees
    assert led.settle("R3 0:00", 101.0, payouts=payouts) == []  # only once
    with pytest.raises(ValueError):
        buy(led, "a", 1, 0.5, 102.0)
    assert len([t for t in led.trades if t["action"] == "settle"]) == len(rows)
    assert paper.Ledger(tmp_path, f"s{seed}").settle("R3 0:00", 103.0, payouts=payouts) == []


@pytest.mark.parametrize("seed", SEEDS)
def test_oversell_rejected_and_sell_all_liquidates(tmp_path, seed):
    rng = random.Random(seed)
    led = ledger(tmp_path, seed)
    qty = rng.randint(1001, 5000)
    for _ in range(0, qty, 1000):
        buy(led, "a", min(1000, qty - len(led.trades) * 1000), 0.4)
    assert led.positions()["a"]["qty"] == qty
    for over in (qty + 1, qty + rng.randint(1, 50)):
        with pytest.raises(ValueError):
            sell(led, "a", over, 0.4, sell_all=True)
        with pytest.raises(ValueError):
            sell(led, "a", over, 0.4)
    with pytest.raises(ValueError):
        sell(led, "a", qty, 0.4)  # above the 1,000 cap without sell_all
    with pytest.raises(ValueError):
        sell(led, "a", qty - 1, 0.4, sell_all=True)  # sell all must be the whole position
    with pytest.raises(ValueError):
        sell(led, "b", 1, 0.4)
    sell(led, "a", qty, 0.45, sell_all=True)
    assert led.positions() == {}
    assert led.summary({})["realized"] == pytest.approx(qty * 0.05)


@pytest.mark.parametrize("seed", SEEDS)
def test_replay_from_disk_equals_memory(tmp_path, seed):
    rng = random.Random(seed)
    led = ledger(tmp_path, seed, matchup=["A", "B"])
    held = {}
    for i in range(60):
        side, price = rng.choice("ab"), rng.randint(1, 99) / 100
        if held.get(side) and rng.random() < 0.4:
            qty = rng.randint(1, held[side])
            sell(led, side, qty, price, i)
            held[side] -= qty
        else:
            qty = rng.randint(1, 100)
            buy(led, side, qty, price, i)
            held[side] = held.get(side, 0) + qty
    if rng.random() < 0.5:
        led.settle("R1 0:00", 99.0, payouts={"T": rng.choice([0.0, 0.5, 1.0])})
    again = paper.Ledger(tmp_path, f"s{seed}", matchup=["A", "B"])
    assert again.trades == led.trades
    bids = {"a": 0.4, "b": 0.6}
    assert again.summary(bids) == led.summary(bids)
    assert again.positions() == led.positions()


def books_and_signals(rng):
    books, signals = {}, []
    for k in range(3):
        ticker = f"T{k}"
        t = 0.0
        rows = []
        for _ in range(40):
            t += rng.uniform(0.5, 6)
            bid = rng.randint(5, 90) / 100
            rows.append(
                {
                    "ts": round(t, 3),
                    "bid": bid,
                    "ask": bid + rng.randint(0, 5) / 100,
                    "size": 50,
                    "status": "active",
                }
            )
        books[ticker] = rows
        for _ in range(10):
            signals.append(
                {
                    "fight": f"F{k}",
                    "day": f"d{k % 2}",
                    "ticker": ticker,
                    "ts": rng.uniform(0, 200),
                    "stop": rng.uniform(0, 220),
                    "p": rng.uniform(0.3, 1.0),
                    "y": rng.choice([0, 1]),
                }
            )
    return signals, books


@pytest.mark.parametrize("seed", SEEDS)
def test_replay_fills_never_after_stop_and_pnl_in_cents(seed):
    rng = random.Random(seed)
    signals, books = books_and_signals(rng)
    stops = {(s["fight"], s["ticker"]): [] for s in signals}
    for s in signals:
        stops[(s["fight"], s["ticker"])].append(s["stop"])
    delay = rng.choice(inplay_replay.DELAYS)
    result = inplay_replay.run(signals, books, delay)
    for tr in result["trades"]:
        assert tr["ts"] < max(stops[(tr["fight"], tr["ticker"])])
        assert tr["fee"] >= 0
        assert cents(tr["cost"]) == cents(tr["cost"]).to_integral_value()
        assert cents(tr["pnl"]) == cents(tr["pnl"]).to_integral_value()
    assert len({t["fight"] for t in result["trades"]}) == len(result["trades"])


def odds_fixture(rng, n=12):
    names = rng.sample([f"Fighter{chr(97 + i)}{chr(97 + j)}" for i in range(6) for j in range(6)], 2 * n)
    fights, odds = [], []
    for i in range(n):
        a, b = names[2 * i], names[2 * i + 1]
        date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=7 * i)
        fights.append(
            {
                "date": date,
                "fighter_a": a,
                "fighter_b": b,
                "result": rng.choice([0.0, 1.0]),
                "p_model": rng.uniform(0.05, 0.95),
            }
        )
        red, blue = (a, b) if rng.random() < 0.5 else (b, a)
        odds.append(
            {
                "date": date,
                "red": red,
                "blue": blue,
                "red_odds": rng.choice([-250, -110, 120, 300]),
                "blue_odds": rng.choice([-300, -105, 150, 220]),
            }
        )
    return pd.DataFrame(fights), pd.DataFrame(odds)


def profits(df):
    return sorted(zip(df["fighter_a"], df["fighter_b"], df["side"], df["profit"].round(9)))


@pytest.mark.parametrize("seed", SEEDS)
def test_backtest_profit_invariant_to_row_order(seed):
    rng = random.Random(seed)
    fights, odds = odds_fixture(rng)
    base = paper_bets(attach_odds(fights, odds), "p_model", 0.05)
    assert len(base)
    f2 = fights.sample(frac=1, random_state=seed).reset_index(drop=True)
    o2 = odds.sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    shuffled = paper_bets(attach_odds(f2, o2), "p_model", 0.05)
    assert profits(shuffled) == profits(base)
    assert shuffled["profit"].sum() == pytest.approx(base["profit"].sum())


@pytest.mark.parametrize("seed", SEEDS)
def test_flipping_fighters_flips_side_keeps_profit(seed):
    rng = random.Random(seed)
    fights, odds = odds_fixture(rng)
    flipped = fights.assign(
        fighter_a=fights["fighter_b"],
        fighter_b=fights["fighter_a"],
        result=1 - fights["result"],
        p_model=1 - fights["p_model"],
    )
    base = paper_bets(attach_odds(fights, odds), "p_model", 0.05)
    flip = paper_bets(attach_odds(flipped, odds), "p_model", 0.05)
    key = lambda df: sorted(zip(df["date"], df["side"], df["profit"].round(9)))
    assert key(flip) == key(base)  # same fighter backed, same money
    assert flip["edge"].sort_values().to_numpy() == pytest.approx(base["edge"].sort_values().to_numpy())
    assert np.isfinite(flip["profit"]).all()
