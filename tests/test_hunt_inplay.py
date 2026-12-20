from ufc_analyzer import paper
from ufc_analyzer.inplay_replay import fee
from ufc_analyzer.ringside_fight import buy_ask


def test_two_cent_move_counts_despite_float_error():
    rows = [{"ts": 0, "bid": 0.44, "ask": 0.46}, {"ts": 10, "bid": 0.46, "ask": 0.48}]
    assert paper.move_delay(rows, 0, 20, 0.02) == (10.0, None)


def test_buy_ask_matches_five_point_margin_exactly():
    # a 5.00-point net edge clears the bar, as it does in the ranked list
    for cents in range(1, 100):
        p = cents / 100
        limit = round(buy_ask(p) / 100 + 0.01, 6) if buy_ask(p) else None
        if limit:
            assert round(p - limit - fee(limit), 6) >= 0.05
        # no higher ask clears it
        higher = [c for c in range(98, 0, -1) if round(p - (c + 1) / 100 - fee((c + 1) / 100), 6) >= 0.05]
        assert buy_ask(p) == (higher[0] if higher else None)
