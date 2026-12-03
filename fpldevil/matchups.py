"""Who each starter faces, using only players who started the previous match.

A player with no specific role is treated as their FPL position. The previous
match is that club's most recent finished Premier League fixture.
"""
from __future__ import annotations

import pandas as pd

from .data import GameData
from .roles import effective_role

# The roles a player is matched against. Coarse FPL positions are the fallback.
FACES = {
    "RW": {"LB", "LWB"},
    "LW": {"RB", "RWB"},
    "RM": {"LB", "LM", "LWB"},
    "LM": {"RB", "RM", "RWB"},
    "ST": {"CB", "LCB", "RCB"},
    "CF": {"CB", "LCB", "RCB"},
    "AM": {"DM"},
    "DM": {"AM"},
    "CM": {"CM"},
    "RB": {"LW", "LM"},
    "LB": {"RW", "RM"},
    "RWB": {"LW", "LM"},
    "LWB": {"RW", "RM"},
    "RCB": {"ST", "CF"},
    "LCB": {"ST", "CF"},
    "CB": {"ST", "CF"},
    "FWD": {"DEF", "CB", "LCB", "RCB", "LB", "RB", "LWB", "RWB"},
    "DEF": {"FWD", "ST", "CF"},
    "MID": {"MID", "AM", "DM", "CM", "LM", "RM", "AM"},
    "GK": set(),
    "GKP": set(),
}


def last_finished_fixture(fixtures: pd.DataFrame, team_id: int) -> pd.Series | None:
    done = fixtures[fixtures["finished"].fillna(False).astype(bool)]
    done = done[(done["team_h"] == team_id) | (done["team_a"] == team_id)]
    if done.empty:
        return None
    cols = [c for c in ("kickoff_time", "event", "id") if c in done.columns]
    return done.sort_values(cols).iloc[-1]


def started_last_match(players: pd.DataFrame, fixtures: pd.DataFrame, histories: dict,
                       team_id: int) -> list[int]:
    """Player ids on ``team_id`` who started that club's previous league match."""
    last = last_finished_fixture(fixtures, team_id)
    if last is None:
        return []
    fid = int(last["id"])
    ids = players.index[players["team"] == team_id]
    started = []
    for pid in ids:
        hist = (histories.get(int(pid)) or {}).get("history") or []
        row = next((h for h in hist if h.get("fixture") == fid), None)
        if row and int(row.get("starts") or 0) > 0:
            started.append(int(pid))
    return started


def _role_of(roles: dict, pid: int, players: pd.DataFrame) -> str:
    row = roles.get("players", {}).get(str(pid))
    if row:
        return effective_role(row)
    return str(players.loc[pid, "pos"]) if "pos" in players.columns else ""


def opponents_for(role: str, opposition: list[tuple[int, str]]) -> list[tuple[int, str]]:
    wanted = FACES.get(role, set())
    return [(pid, opp) for pid, opp in opposition if opp in wanted]


def format_matchups(data: GameData, roles: dict, histories: dict, gw: int) -> str:
    fx = data.fixtures[data.fixtures["event"] == gw]
    if fx.empty:
        return f"No fixtures in GW{gw}."
    short = data.teams["short_name"] if "short_name" in data.teams.columns else None
    lines = [f"GW{gw} matchups, using only players who started their club's previous match"]
    for _, fixture in fx.sort_values("kickoff_time" if "kickoff_time" in fx.columns else "id").iterrows():
        home, away = int(fixture["team_h"]), int(fixture["team_a"])
        hn = str(short.loc[home]) if short is not None else str(home)
        an = str(short.loc[away]) if short is not None else str(away)
        lines.append(f"\n{hn} vs {an}")
        for side, other, label in ((home, away, hn), (away, home, an)):
            starters = started_last_match(data.players, data.fixtures, histories, side)
            opposition = [(_role_of(roles, pid, data.players), pid) for pid in
                          started_last_match(data.players, data.fixtures, histories, other)]
            opp_pairs = [(pid, role) for role, pid in opposition]
            if not starters:
                lines.append(f"  {label}: no recorded starters from the previous match")
                continue
            for pid in starters:
                role = _role_of(roles, pid, data.players)
                faced = opponents_for(role, opp_pairs)
                names = ", ".join(f"{data.name(op)} {orole}" for op, orole in faced) or "none"
                lines.append(f"  {data.name(pid)} {role} faces {names}")
    return "\n".join(lines)
