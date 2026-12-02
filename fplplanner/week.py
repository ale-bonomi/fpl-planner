"""This week's team sheet for the local page.

The lineup, captain and vice are the squad you already own. Transfers come
from the short-horizon plan and are not applied to that lineup. Injury text,
playing chance and return dates come from the FPL feed, using the same
return-date parser as the projections.
"""
from __future__ import annotations

import pandas as pd

from .api import FPLClient
from .config import PlannerParams, apply_plan_mode
from .data import GameData, load_game_data
from .optimizer import plan_with_chips
from .projections import _return_date, fetch_histories, project, quick_candidates
from .report import _fixture_for, _pair_points, pair_transfers, week_sheet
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


def _watch(data, proj, plan, team: ManagerTeam) -> dict:
    if not plan.gws:
        return {"status": plan.status, "moves": [], "hits": 0,
                "free_transfers": team.free_transfers, "note": plan.status}
    g = plan.gws[0]
    pairs = pair_transfers(data, g.transfers_out, g.transfers_in)
    moves = []
    for outgoing, incoming in pairs:
        this, later = _pair_points(proj, plan, outgoing, incoming)
        inn = data.players.loc[incoming]
        short = data.teams.loc[inn["team"], "short_name"] if "short_name" in data.teams.columns else ""
        moves.append({
            "out": data.name(outgoing),
            "out_id": int(outgoing),
            "in": data.name(incoming),
            "in_id": int(incoming),
            "in_team": str(short),
            "in_pos": str(inn["pos"]),
            "in_price": round(float(inn["price"]), 1),
            "this": round(this, 1),
            "later": round(later, 1),
            "fixture": _fixture_for(data, proj, incoming, g.gw),
        })
    note = None
    if plan.status != "optimal":
        note = f"Solver status: {plan.status}."
    return {
        "status": plan.status,
        "moves": moves,
        "hits": int(g.hits),
        "free_transfers": team.free_transfers,
        "bank": round(float(team.bank), 1),
        "note": note,
    }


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
        plan = plan_with_chips(proj.ev[gws], data.players, team.players, team.bank,
                               team.free_transfers, team.chips_available, team.selling_price, pp)
        watch = _watch(data, proj, plan, team)
    except Exception as exc:  # noqa: BLE001
        watch = {"status": "failed", "moves": [], "hits": 0,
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
        "notes": list(team.notes),
    }
