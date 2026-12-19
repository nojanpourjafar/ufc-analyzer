import random

from ufc_analyzer.vision import agreement as ag


def row(w, pos, ctl, blind):
    return {
        "window": w,
        "key": ("r:" if blind else "") + w,
        "blind": blind,
        "position": pos,
        "control": ctl,
        "source": "person",
    }


def make(pairs):
    rows = []
    for i, (a, b) in enumerate(pairs):
        rows += [row(f"w{i}", *a, False), row(f"w{i}", *b, True)]
    return rows


def test_perfect():
    p = [
        (("clinch", "A"), ("clinch", "A")),
        (("ground", "B"), ("ground", "B")),
        (("back", "none"), ("back", "none")),
    ]
    c = ag.consistency(make(p * 5), draws=200)
    assert c["position"]["agreement"] == 1 and c["position"]["kappa"] == 1
    assert c["control"]["kappa"] == 1


def test_pairing_ignores_order():
    rows = make([(("clinch", "A"), ("ground", "B"))] * 2)
    rows.reverse()
    assert [(o["position"], r["position"]) for o, r in ag.pairs(rows)] == [("clinch", "ground")] * 2


def test_too_few():
    c = ag.consistency(make([(("clinch", "A"), ("clinch", "B"))] * 9))
    assert c["position"]["kappa"] is None and c["position"]["note"] == "too few repeats yet"
    assert c["position"]["n"] == 9 and c["control"]["agreed"] == 0
    assert "too few repeats yet" in ag.lines(c)[1]


def test_random_is_near_zero():
    r = random.Random(1)
    p = [(("clinch", r.choice("AB")), ("clinch", r.choice("AB"))) for _ in range(400)]
    k = ag.consistency(make(p), draws=300)["control"]
    assert abs(k["kappa"]) < 0.15 and k["ci"][0] < 0 < k["ci"][1]


def test_known_kappa():
    # 20 pairs: 10 yes/yes, 5 yes/no, 5 no/no -> po=.75, pe=.75*.5+.25*.5=.5, kappa=.5
    a = ["y"] * 15 + ["n"] * 5
    b = ["y"] * 10 + ["n"] * 10
    assert abs(ag.kappa(a, b) - 0.5) < 1e-9


def test_unclear_and_apart_handling():
    p = (
        [(("clinch", "A"), ("clinch", "unclear"))]
        + [(("apart", "none"), ("apart", "none"))] * 10
        + [(("ground", "B"), ("ground", "B"))] * 10
    )
    c = ag.consistency(make(p), draws=100)
    assert c["control"]["n"] == 10 and c["control"]["unclear"] == 1 and c["control"]["labels"] == 22
