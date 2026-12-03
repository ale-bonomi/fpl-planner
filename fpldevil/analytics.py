"""How your transfers and captain picks have scored, in hindsight.

A transfer is judged over the weeks you held the player you bought: from the
gameweek it was made until the week before he was sold again, or the last
finished gameweek. Inside that window the points of the player who came in are
set against the points of the player who went out, whether or not either one
started for you. A Free Hit transfer counts for that one week only, because the
squad reverts. Hits are taken from the history, per gameweek, and reported
beside the transfer total.

A captain pick is judged against the best scorer in that week's starting XI.
When the captain played no minutes the vice takes the armband, as FPL does.
The points left behind are the gap times the extra multiplier.
"""
from __future__ import annotations

from .api import FPLClient
from .data import GameData, load_game_data


def _live_points(client: FPLClient, gw: int) -> tuple[dict[int, int], dict[int, int]]:
    points: dict[int, int] = {}
    minutes: dict[int, int] = {}
    for row in client.event_live(int(gw)).get("elements", []) or []:
        stats = row.get("stats") or {}
        pid = int(row["id"])
        points[pid] = int(stats.get("total_points") or 0)
        minutes[pid] = int(stats.get("minutes") or 0)
    return points, minutes


def _finished(data: GameData) -> list[int]:
    events = data.events
    if "finished" in events.columns:
        done = [int(gw) for gw in events.index if bool(events.loc[gw, "finished"])]
    else:
        done = list(range(1, data.next_gw))
    return sorted(gw for gw in done if gw < data.next_gw)


def _name(data: GameData, pid: int) -> str:
    return data.name(pid) if pid in data.players.index else str(pid)


def _team(data: GameData, pid: int) -> str:
    if pid not in data.players.index:
        return ""
    club = data.players.loc[pid, "team"]
    if "short_name" in data.teams.columns and club in data.teams.index:
        return str(data.teams.loc[club, "short_name"])
    return str(club)


def build_analytics(client: FPLClient, team_id: int, ctx=None) -> dict:
    data = ctx.data if ctx is not None else load_game_data(client)
    entry = client.entry(int(team_id))
    history = client.entry_history(int(team_id))
    try:
        transfers = list(client.transfers(int(team_id)) or [])
    except Exception:  # noqa: BLE001
        transfers = []
    started = int(entry.get("started_event") or 1)
    finished = [gw for gw in _finished(data) if gw >= started]
    last = finished[-1] if finished else None
    chips = {int(c["event"]): str(c["name"]) for c in history.get("chips", []) or []}
    weeks = {int(h["event"]): h for h in history.get("current", []) or []}

    live: dict[int, tuple[dict[int, int], dict[int, int]]] = {}

    def points(gw: int) -> dict[int, int]:
        if gw not in live:
            try:
                live[gw] = _live_points(client, gw)
            except Exception:  # noqa: BLE001
                live[gw] = ({}, {})
        return live[gw][0]

    def minutes(gw: int) -> dict[int, int]:
        points(gw)
        return live[gw][1]

    # -------------------------------------------------------- transfers
    ordered = sorted(transfers, key=lambda t: (int(t["event"]), str(t.get("time", ""))))
    rows = []
    for i, t in enumerate(ordered):
        gw = int(t["event"])
        pid_in, pid_out = int(t["element_in"]), int(t["element_out"])
        chip = chips.get(gw)
        if chip == "freehit":
            end = gw
        else:
            end = last
            for later in ordered[i + 1:]:
                if int(later["event"]) > gw and int(later["element_out"]) == pid_in \
                        and chips.get(int(later["event"])) != "freehit":
                    end = int(later["event"]) - 1
                    break
        window = [g for g in finished if gw <= g <= (end or 0)]
        pin = sum(points(g).get(pid_in, 0) for g in window)
        pout = sum(points(g).get(pid_out, 0) for g in window)
        rows.append({
            "gw": gw,
            "in": _name(data, pid_in), "in_team": _team(data, pid_in),
            "out": _name(data, pid_out), "out_team": _team(data, pid_out),
            "in_cost": round(float(t.get("element_in_cost") or 0) / 10, 1),
            "out_cost": round(float(t.get("element_out_cost") or 0) / 10, 1),
            "chip": chip if chip in ("wildcard", "freehit") else None,
            "from": window[0] if window else None,
            "to": window[-1] if window else None,
            "weeks": len(window),
            "in_points": pin,
            "out_points": pout,
            "delta": pin - pout,
            "pending": not window,
        })
    judged = [row for row in rows if not row["pending"]]
    hits = sum(int(weeks[g].get("event_transfers_cost") or 0) for g in weeks if g in finished)

    # --------------------------------------------------------- captains
    captains = []
    for gw in finished:
        try:
            picks = client.picks(int(team_id), gw)
        except Exception:  # noqa: BLE001
            continue
        chosen = picks.get("picks", []) or []
        if not chosen:
            continue
        pts, mins = points(gw), minutes(gw)
        bench_boost = picks.get("active_chip") == "bboost" or chips.get(gw) == "bboost"
        playing = [p for p in chosen if bench_boost or int(p.get("position", 99)) <= 11]
        cap = next((p for p in chosen if p.get("is_captain")), None)
        vice = next((p for p in chosen if p.get("is_vice_captain")), None)
        if cap is None:
            continue
        mult = max(2, int(cap.get("multiplier") or 2))
        if picks.get("active_chip") == "3xc" or chips.get(gw) == "3xc":
            mult = 3
        wearer = cap
        if mins.get(int(cap["element"]), 0) == 0 and vice is not None \
                and mins.get(int(vice["element"]), 0) > 0:
            wearer = vice
        wearer_id = int(wearer["element"])
        best = max(playing, key=lambda p: pts.get(int(p["element"]), 0))
        best_id = int(best["element"])
        cap_pts = pts.get(wearer_id, 0)
        best_pts = pts.get(best_id, 0)
        captains.append({
            "gw": gw,
            "captain": _name(data, wearer_id),
            "picked": _name(data, int(cap["element"])),
            "vice_on": wearer is not cap,
            "points": cap_pts,
            "multiplier": mult,
            "best": _name(data, best_id),
            "best_points": best_pts,
            "lost": (best_pts - cap_pts) * (mult - 1),
            "right": best_pts <= cap_pts,
        })

    season = [{
        "gw": int(g),
        "points": int(weeks[g].get("points") or 0),
        "total": int(weeks[g].get("total_points") or 0),
        "rank": weeks[g].get("overall_rank"),
        "hits": int(weeks[g].get("event_transfers_cost") or 0),
        "transfers": int(weeks[g].get("event_transfers") or 0),
        "bench": int(weeks[g].get("points_on_bench") or 0),
        "chip": chips.get(g),
    } for g in sorted(weeks) if g in finished]

    delta = sum(row["delta"] for row in judged)
    return {
        "team": {"id": int(team_id),
                 "name": f"{entry.get('name', '')} ({entry.get('player_first_name', '')} "
                         f"{entry.get('player_last_name', '')})".strip()},
        "last_gw": last,
        "transfers": {
            "rows": rows,
            "count": len(rows),
            "judged": len(judged),
            "delta": delta,
            "hits": hits,
            "net": delta - hits,
            "won": sum(1 for row in judged if row["delta"] > 0),
            "lost": sum(1 for row in judged if row["delta"] < 0),
            "best": sorted(judged, key=lambda r: -r["delta"])[:3],
            "worst": sorted(judged, key=lambda r: r["delta"])[:3],
        },
        "captains": {
            "rows": captains,
            "points": sum(row["points"] * (row["multiplier"] - 1) for row in captains),
            "lost": sum(row["lost"] for row in captains),
            "right": sum(1 for row in captains if row["right"]),
            "weeks": len(captains),
        },
        "season": season,
    }
