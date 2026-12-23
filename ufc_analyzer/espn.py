"""The next UFC card and its betting lines, from ESPN's public JSON API."""

from __future__ import annotations

import json
import urllib.request
from http.client import HTTPException

import pandas as pd

SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
ODDS_URL = (
    "https://sports.core.api.espn.com/v2/sports/mma/leagues/ufc/events/{event}/competitions/{fight}/odds"
)
WITHDRAWN = ("STATUS_CANCELED", "STATUS_CANCELLED", "STATUS_POSTPONED")
CARD_COLUMNS = ["event_id", "event", "fight_id", "start", "weight_class", "fighter_1", "fighter_2", "id_1", "id_2",
                "state", "bout_order"]  # fmt: skip


def get_json(url: str, timeout: float = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ufc-analyzer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _complete_bout(comp: dict) -> bool:
    if not isinstance(comp, dict) or not str(comp.get("id") or "").strip():
        return False
    fighters = comp.get("competitors")
    if not isinstance(fighters, list) or len(fighters) != 2:
        return False
    for fighter in fighters:
        if not isinstance(fighter, dict) or not isinstance(fighter.get("athlete"), dict):
            return False
        name = fighter["athlete"].get("displayName")
        if not isinstance(name, str) or not name.strip():
            return False
    return True


def parse_card(scoreboard: dict) -> pd.DataFrame:
    """One row per fight on the events in the scoreboard. bout_order counts up to the main event."""
    if not isinstance(scoreboard, dict):
        raise TypeError("ESPN scoreboard is not a JSON object")
    rows = []
    for event in scoreboard.get("events") or []:
        event_id = event.get("id")
        competitions = event.get("competitions", [])
        # Dropping just one bout could make an event in progress look safe to predict.
        if (
            event_id is None
            or not isinstance(competitions, list)
            or not all(map(_complete_bout, competitions))
        ):
            print(f"ESPN skipped incomplete event {event.get('name', '')!r} (ID {event_id!r})")
            continue
        event_status = (event.get("status") or {}).get("type") or {}
        if event_status.get("name") in WITHDRAWN:
            continue
        for order, comp in enumerate(competitions):
            status = comp.get("status", {}).get("type", {})
            if status.get("name") in WITHDRAWN:
                continue
            state = status.get("state", "")
            # A partial scoreboard may list only the remaining bouts of a live card.
            if state == "pre":
                state = event_status.get("state", state)
            fighters = sorted(comp["competitors"], key=lambda c: c.get("order", 0))
            ids = [str(c.get("id") or "").strip() or None for c in fighters]
            rows.append(
                {
                    "event_id": str(event_id),
                    "event": event.get("name", ""),
                    "fight_id": str(comp["id"]).strip(),
                    "start": comp.get("date") or event.get("date"),
                    "weight_class": comp.get("type", {}).get("abbreviation", ""),
                    "fighter_1": fighters[0]["athlete"]["displayName"],
                    "fighter_2": fighters[1]["athlete"]["displayName"],
                    "id_1": ids[0],
                    "id_2": ids[1],
                    "state": state,
                    "bout_order": order,
                }
            )
    card = pd.DataFrame(rows, columns=CARD_COLUMNS)
    card["start"] = pd.to_datetime(card["start"], format="mixed", utc=True, errors="coerce")
    return card


def parse_moneylines(odds: dict | None) -> dict[str, float]:
    """{ESPN athlete id: American moneyline} from DraftKings; a feed that names no provider is taken as is."""
    if not isinstance(odds, dict):
        return {}
    for item in odds.get("items") or []:
        name = (item.get("provider") or {}).get("name") or "DraftKings"
        if "draftkings" not in name.lower().replace(" ", ""):
            continue
        lines = {}
        for side in ("homeAthleteOdds", "awayAthleteOdds"):
            o = item.get(side) or {}
            ref = (o.get("athlete") or {}).get("$ref", "")
            athlete = ref.rsplit("/athletes/", 1)[-1].split("?")[0] if "/athletes/" in ref else ""
            if athlete and o.get("moneyLine") is not None:
                lines[athlete] = float(o["moneyLine"])
        if len(lines) == 2:
            return lines
    return {}


def fetch_card() -> pd.DataFrame:
    """The scoreboard's card plus ml_1 / ml_2 moneylines where ESPN has them (NaN otherwise)."""
    card = parse_card(get_json(SCOREBOARD_URL))
    ml1, ml2 = [], []
    for f in card.itertuples():
        try:
            lines = parse_moneylines(get_json(ODDS_URL.format(event=f.event_id, fight=f.fight_id)))
        except (OSError, HTTPException, ValueError, TypeError, AttributeError, OverflowError):
            lines = {}  # odds are optional: the picks don't depend on them
        ml1.append(lines.get(f.id_1, float("nan")))
        ml2.append(lines.get(f.id_2, float("nan")))
    return card.assign(ml_1=ml1, ml_2=ml2)
