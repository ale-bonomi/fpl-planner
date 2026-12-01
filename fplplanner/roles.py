"""Every FPL player, with a specific role you can set.

The FPL feed only knows goalkeeper, defender, midfielder and forward. The role
is the more specific job: right back, left centre-back, defensive midfielder,
right mid, and so on. Names and clubs are refreshed from FPL. A role you have
already set is kept.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import POSITIONS

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "player_roles.json"

ROLES = {
    "gk": "GK", "goalkeeper": "GK",
    "rb": "RB", "right back": "RB",
    "rcb": "RCB", "right center back": "RCB", "right centre back": "RCB", "right centerback": "RCB",
    "cb": "CB", "center back": "CB", "centre back": "CB", "centerback": "CB",
    "lcb": "LCB", "left center back": "LCB", "left centre back": "LCB", "left centerback": "LCB",
    "lb": "LB", "left back": "LB",
    "rwb": "RWB", "right wing back": "RWB", "right wingback": "RWB",
    "lwb": "LWB", "left wing back": "LWB", "left wingback": "LWB",
    "dm": "DM", "defensive midfielder": "DM", "defensive mid": "DM",
    "cm": "CM", "central midfielder": "CM", "center mid": "CM", "centre mid": "CM",
    "am": "AM", "attacking midfielder": "AM", "attacking mid": "AM",
    "rm": "RM", "right mid": "RM", "right midfielder": "RM",
    "lm": "LM", "left mid": "LM", "left midfielder": "LM",
    "rw": "RW", "right winger": "RW", "right wing": "RW",
    "lw": "LW", "left winger": "LW", "left wing": "LW",
    "st": "ST", "striker": "ST",
    "cf": "CF", "center forward": "CF", "centre forward": "CF",
}


def normalise_role(text: str) -> str:
    key = " ".join(text.strip().lower().split())
    if key not in ROLES:
        known = ", ".join(sorted(set(ROLES.values())))
        raise ValueError(f"Unknown role {text!r}. Use one of: {known}.")
    return ROLES[key]


def load_roles(path: Path | str = DEFAULT_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return {"players": {}}
    data = json.loads(path.read_text())
    data.setdefault("players", {})
    return data


def save_roles(data: dict, path: Path | str = DEFAULT_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def sync_players(players: pd.DataFrame, teams: pd.DataFrame, path: Path | str = DEFAULT_PATH) -> tuple[int, int]:
    """Refresh names and clubs from FPL. Returns (added, kept_roles)."""
    data = load_roles(path)
    book = data["players"]
    short = teams["short_name"] if "short_name" in teams.columns else None
    added = kept = 0
    for pid, row in players.iterrows():
        key = str(int(pid))
        team_id = row["team"]
        if short is not None and team_id in short.index:
            club = str(short.loc[team_id])
        else:
            club = str(team_id)
        first = str(row["first_name"]) if "first_name" in players.columns and pd.notna(row["first_name"]) else ""
        second = str(row["second_name"]) if "second_name" in players.columns and pd.notna(row["second_name"]) else ""
        name = f"{first} {second}".strip() or str(row["web_name"])
        prev = book.get(key, {})
        if key not in book:
            added += 1
        if prev.get("role"):
            kept += 1
        book[key] = {
            "name": name,
            "web_name": str(row["web_name"]),
            "team": club,
            "fpl_pos": str(row["pos"]) if "pos" in players.columns else POSITIONS.get(int(row["element_type"]), ""),
            "role": prev.get("role"),
        }
    save_roles(data, path)
    return added, kept


def find_players(data: dict, query: str) -> list[tuple[str, dict]]:
    if str(query).isdigit() and str(query) in data["players"]:
        return [(str(query), data["players"][str(query)])]
    q = query.strip().lower()
    hits = []
    for pid, row in data["players"].items():
        names = {row["web_name"].lower(), row["name"].lower()}
        if q in names:
            hits.append((pid, row))
    return hits


def set_role(query: str, role: str, path: Path | str = DEFAULT_PATH) -> tuple[str, dict]:
    data = load_roles(path)
    hits = find_players(data, query)
    if not hits:
        raise ValueError(f"No player named {query!r}. Run 'fpl-planner roles sync' if the list is empty.")
    if len(hits) > 1:
        listed = ", ".join(f"{row['name']} ({row['team']}, id {pid})" for pid, row in hits)
        raise ValueError(f"{query!r} matches more than one player: {listed}. Use the id.")
    pid, row = hits[0]
    row["role"] = normalise_role(role)
    data["players"][pid] = row
    save_roles(data, path)
    return pid, row


def format_roles(data: dict, only_unset: bool = False, role: str | None = None) -> str:
    rows = []
    for pid, row in data["players"].items():
        if only_unset and row.get("role"):
            continue
        if role and row.get("role") != normalise_role(role):
            continue
        rows.append(row)
    rows.sort(key=lambda r: (r["team"], r["fpl_pos"], r["web_name"]))
    if not rows:
        return "No players."
    lines = [f"{r['web_name']:<18} {r['team']:<6} {r['fpl_pos']:<4} {r['role'] or '-'}" for r in rows]
    unset = sum(1 for r in data["players"].values() if not r.get("role"))
    lines.append(f"{len(data['players'])} players, {unset} without a specific role")
    return "\n".join(lines)
