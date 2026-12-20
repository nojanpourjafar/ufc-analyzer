from ufc_analyzer import paper
from ufc_analyzer.inplay_replay import fee


def test_two_cent_move_counts_despite_float_error():
    rows = [{"ts": 0, "bid": 0.44, "ask": 0.46}, {"ts": 10, "bid": 0.46, "ask": 0.48}]
    assert paper.move_delay(rows, 0, 20, 0.02) == (10.0, None)
