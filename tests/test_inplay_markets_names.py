"""Kalshi labels that write a fighter's name differently from ESPN, with real examples."""

import pytest

from ufc_analyzer import inplay_markets as markets


def pair(x, y):
    event = "KXUFCFIGHT-26DEC12AAABBB"
    return [
        {
            "ticker": f"{event}-{i}",
            "event_ticker": event,
            "yes_sub_title": name,
            "rules_primary": f"If {name} wins the {x} vs {y} professional MMA fight originally "
            "scheduled for Dec 12, 2026, then the market resolves to Yes.",
        }
        for i, name in enumerate((x, y))
    ]


def mapped(labels, a, b):
    return markets.winner_pair(pair(*labels), a, b, "2026-12-12")


@pytest.mark.parametrize(
    "kalshi,espn",
    [
        ("Alex Sandro Silva Pereira", "Alex Pereira"),
        ("Brandon Carrillo Moreno", "Brandon Moreno"),
        ("Christopher Nicolas Padilla", "Chris Padilla"),
        ("Christian Duncan", "Christian Leroy Duncan"),
        ("Khalil Rountree", "Khalil Rountree Jr."),
    ],
)
def test_fuller_names_map_when_the_opponent_is_exact(kalshi, espn):
    sides = mapped((kalshi, "Sergei Pavlovich"), espn, "Sergei Pavlovich")
    assert list(sides.values()) == ["a", "b"]
    sides = mapped((kalshi, "Sergei Pavlovich"), "Sergei Pavlovich", espn)
    assert list(sides.values()) == ["b", "a"]


@pytest.mark.parametrize(
    "labels,a,b",
    [
        # Another person with the same surname.
        (("Ismael Bonfim", "Chase Hooper"), "Gabriel Bonfim", "Chase Hooper"),
        # A surname alone, a changed surname, a transliteration and a reversed order.
        (("Pereira", "Chase Hooper"), "Alex Pereira", "Chase Hooper"),
        (("Alex Sandro Pereira Silva", "Chase Hooper"), "Alex Pereira", "Chase Hooper"),
        (("Jasmin Lucindo", "Chase Hooper"), "Iasmin Lucindo", "Chase Hooper"),
        (("Yadong Song", "Chase Hooper"), "Song Yadong", "Chase Hooper"),
        # Neither corner exact: nothing fixes which bout this is.
        (("Christopher Padilla", "Jose Delgado"), "Chris Padilla", "Jose Miguel Delgado"),
        # Either reading fits, so none is taken.
        (("Chris Silva", "Christopher Silva"), "Chris Silva", "Jo Silva"),
    ],
)
def test_doubtful_names_stay_unmapped(labels, a, b):
    assert mapped(labels, a, b) == {}


def test_exact_names_keep_their_corners_even_when_the_two_look_alike():
    sides = mapped(("Chris Silva", "Christopher Silva"), "Christopher Silva", "Chris Silva")
    assert list(sides.values()) == ["b", "a"]
