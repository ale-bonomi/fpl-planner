"""This week's team sheet for the local page.

The lineup, captain and vice are the squad you already own. The transfer
watchlist is the best single moves, ranked, and none of them are applied.
Injury text,
playing chance and return dates come from the FPL feed, using the same
return-date parser as the projections.
"""
from __future__ import annotations

import pandas as pd

from .api import FPLClient
from .channels import SUMMARY_PATH, load_summary, week_board
from .config import PlannerParams, apply_plan_mode
from .data import GameData, load_game_data
from .optimizer import rank_transfers
from .projections import _return_date, fetch_histories, project, quick_candidates
from .report import _fixture_for, week_sheet
from .squad import ManagerTeam, load_manager_team

_STATUS = {
    "a": "Available",
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
    "n": "Unavailable",
}


def injury_record(news: str, status: str, chance, ref: pd.Timestamp) -> dict | None:
    """A squad player's FPL news, or None when nothing is flagged."""
    status = status or "a"
    if chance is None or (isinstance(chance, float) and pd.isna(chance)):
        chance_i = None
    else:
        chance_i = int(chance)
    news = (news or "").strip()
    if status == "a" and chance_i in (None, 100) and not news:
        return None
    back = _return_date(news, ref)
    if back is not None:
        when = f"{int(back.day)} {back.strftime('%b')}"
        kind = "Suspended until" if status == "s" or "suspended" in news.lower() else "Expected back"
        when_label = f"{kind} {when}"
    elif "unknown" in news.lower():
        when_label = "Unknown return date"
    else:
        when_label = None
    label = _STATUS.get(status, status)
    bits = [label]
    if chance_i is not None:
        bits.append(f"{chance_i}% chance of playing")
    if when_label:
        bits.append(when_label)
    card = when_label or (f"{chance_i}% chance" if chance_i is not None and chance_i < 100 else label)
    return {
        "status": status,
        "label": label,
        "chance": chance_i,
        "news": news,
        "return": when_label,
        "summary": " · ".join(bits),
        "card": card,
    }


def _ref(data: GameData) -> pd.Timestamp:
    ref = data.deadline(data.next_gw)
    if ref is None or pd.isna(ref):
        return pd.Timestamp.now(tz="UTC")
    return ref


def _player(data: GameData, proj, pid: int, gw: int, ref: pd.Timestamp) -> dict:
    row = data.players.loc[pid]
    short = data.teams.loc[row["team"], "short_name"] if "short_name" in data.teams.columns else str(row["team"])
    try:
        xpts = float(proj.ev.at[pid, gw])
    except (KeyError, TypeError, ValueError):
        xpts = 0.0
    minutes = None
    try:
        raw = float(proj.xmins.at[pid, gw])
        if not pd.isna(raw):
            minutes = int(round(raw))
    except (KeyError, TypeError, ValueError):
        minutes = None
    note = injury_record(str(row.get("news") or ""), str(row.get("status") or "a"),
                         row.get("chance_of_playing_next_round"), ref)
    return {
        "id": int(pid),
        "name": str(row["web_name"]),
        "team": str(short),
        "pos": str(row["pos"]),
        "price": round(float(row["price"]), 1),
        "xpts": round(xpts, 1),
        "minutes": minutes,
        "fixture": _fixture_for(data, proj, int(pid), gw),
        "availability": note,
    }


def _watch(data, proj, ranked, team: ManagerTeam, gw: int) -> dict:
    moves = []
    for move in ranked:
        inn = data.players.loc[move.in_id]
        short = data.teams.loc[inn["team"], "short_name"] if "short_name" in data.teams.columns else ""
        moves.append({
            "rank": move.rank,
            "out": data.name(move.out_id),
            "out_id": int(move.out_id),
            "in": data.name(move.in_id),
            "in_id": int(move.in_id),
            "in_team": str(short),
            "in_pos": str(inn["pos"]),
            "in_price": round(float(inn["price"]), 1),
            "this": round(move.this_week, 1),
            "later": round(move.later, 1),
            "net": round(move.net, 1),
            "hits": move.hits,
            "fixture": _fixture_for(data, proj, move.in_id, gw),
        })
    return {
        "moves": moves,
        "hits": moves[0]["hits"] if moves else 0,
        "free_transfers": team.free_transfers,
        "bank": round(float(team.bank), 1),
        "note": None,
    }


def _matchups(data: GameData, owned: list[int], gw: int) -> dict:
    empty = {"typical": None, "from": None, "to": None,
             "owned": {"best": [], "worst": []}, "league": {"best": [], "worst": []}}
    if not SUMMARY_PATH.exists():
        return empty
    return week_board(data, load_summary(), owned, gw)


def build_week(client: FPLClient, team_id: int, *, history_top: int = 150,
               mode: str = "short", time_limit: float = 45.0) -> dict:
    """Lineup for the current squad, plus a transfer watchlist and injuries."""
    data = load_game_data(client)
    team = load_manager_team(client, data, int(team_id))
    extra = list(team.players)
    hist_ids = set(extra)
    if history_top:
        hist_ids |= set(quick_candidates(data, history_top))
    histories = fetch_histories(client, data, sorted(hist_ids)) if hist_ids else {}
    proj = project(data, histories=histories)
    gw = data.next_gw
    ref = _ref(data)
    sheet = week_sheet(data, proj, team.players, gw)
    by_pos = {"GKP": [], "DEF": [], "MID": [], "FWD": []}
    cards = {}
    for pid in sheet.lineup:
        card = _player(data, proj, pid, gw, ref)
        if pid == sheet.captain:
            card["armband"] = "C"
        elif pid == sheet.vice:
            card["armband"] = "V"
        else:
            card["armband"] = None
        cards[pid] = card
        by_pos[card["pos"]].append(card)
    bench = []
    for i, pid in enumerate(sheet.bench):
        card = _player(data, proj, pid, gw, ref)
        card["slot"] = "GK" if i == 0 else str(i)
        bench.append(card)
        cards[pid] = card
    covers = []
    for starter, sub in sheet.covers.items():
        covers.append({
            "starter": data.name(starter),
            "sub": data.name(sub) if sub is not None else None,
        })
    injuries = []
    for pid in team.players:
        card = cards.get(pid) or _player(data, proj, pid, gw, ref)
        if card["availability"]:
            injuries.append({"name": card["name"], "team": card["team"], "pos": card["pos"],
                             **card["availability"]})
    pp = PlannerParams(allow_chips=False)
    apply_plan_mode(pp, mode, len(data.remaining_gws))
    pp.time_limit = time_limit
    gws = list(data.remaining_gws)[:pp.horizon]
    try:
        ranked = rank_transfers(proj.ev[gws], data.players, team.players, team.bank,
                                team.free_transfers, team.selling_price, pp)
        watch = _watch(data, proj, ranked, team, gw)
    except Exception as exc:  # noqa: BLE001
        watch = {"moves": [], "hits": 0,
                 "free_transfers": team.free_transfers, "bank": round(float(team.bank), 1),
                 "note": str(exc)}
    deadline = data.deadline(gw)
    return {
        "team": {"id": int(team_id), "name": team.name, "bank": round(float(team.bank), 1),
                 "free_transfers": team.free_transfers},
        "gw": gw,
        "deadline": None if deadline is None or pd.isna(deadline) else deadline.isoformat(),
        "formation": sheet.formation,
        "xpts": round(float(sheet.xpts), 1),
        "rows": [by_pos["GKP"], by_pos["DEF"], by_pos["MID"], by_pos["FWD"]],
        "bench": bench,
        "covers": covers,
        "transfers": watch,
        "injuries": injuries,
        "matchups": _matchups(data, team.players, gw),
        "notes": list(team.notes),
    }
