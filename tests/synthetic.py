"""Generate a fake-but-realistic FPL API snapshot (same JSON shapes as the real API).

Used by the tests and for trying the tool without network access:
    python -m tests.synthetic /tmp/fpl-demo
    fpl-planner --offline /tmp/fpl-demo plan 999
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

TEAM_NAMES = ["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Burnley",
              "Chelsea", "Crystal Palace", "Everton", "Fulham", "Leeds", "Liverpool",
              "Man City", "Man Utd", "Newcastle", "Nott'm Forest", "Spurs", "Sunderland",
              "West Ham", "Wolves"]
SHORT = ["ARS", "AVL", "BOU", "BRE", "BHA", "BUR", "CHE", "CRY", "EVE", "FUL", "LEE", "LIV",
         "MCI", "MUN", "NEW", "NFO", "TOT", "SUN", "WHU", "WOL"]
ROSTER = {1: 2, 2: 6, 3: 6, 4: 4}
NEXT_GW = 14
ENTRY_ID = 999


def _round_robin(n):
    teams = list(range(1, n + 1))
    rounds = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = teams[i], teams[n - 1 - i]
            pairs.append((a, b) if r % 2 == 0 else (b, a))
        rounds.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds + [[(b, a) for a, b in rd] for rd in rounds]


def generate(out_dir: str | Path, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 8, 21, 17, 30, tzinfo=timezone.utc)
    att = rng.normal(0, 0.25, 20); dfn = rng.normal(0, 0.2, 20)
    att[[0, 11, 12]] += 0.35; dfn[[0, 11, 12]] -= 0.3   # three strong sides

    # ------------------------------------------------------------- fixtures
    fixtures = []
    fid = 1
    for gw, rd in enumerate(_round_robin(20), start=1):
        for h, a in rd:
            fixtures.append({"id": fid, "event": gw, "team_h": h, "team_a": a,
                             "kickoff_time": (start + timedelta(days=7 * (gw - 1))).isoformat().replace("+00:00", "Z"),
                             "finished": False, "team_h_score": None, "team_a_score": None,
                             "team_h_difficulty": 3, "team_a_difficulty": 3})
            fid += 1
    # GW16: two fixtures postponed (blank for 4 teams), rescheduled into GW25 (double)
    moved = [f for f in fixtures if f["event"] == 16][:2]
    for f in moved:
        f["event"] = 25
    # one more fixture with no date at all
    [f for f in fixtures if f["event"] == 30][0]["event"] = None

    lam = lambda h, a: (np.exp(0.2 + 0.25 + att[h - 1] + dfn[a - 1]), np.exp(0.2 + att[a - 1] + dfn[h - 1]))
    for f in fixtures:
        if f["event"] is not None and f["event"] < NEXT_GW:
            lh, la = lam(f["team_h"], f["team_a"])
            f.update(finished=True, team_h_score=int(rng.poisson(lh)), team_a_score=int(rng.poisson(la)))

    # --------------------------------------------------------------- players
    elements, histories = [], {}
    pid = 1
    for t in range(1, 21):
        for pos, n in ROSTER.items():
            for k in range(n):
                quality = rng.beta(2, 3) if k >= (1 if pos == 1 else 3) else rng.beta(5, 2)
                if pos == 1:
                    price = 4.0 + 1.5 * quality
                elif pos == 2:
                    price = 4.0 + 2.5 * quality
                elif pos == 3:
                    price = 4.5 + 8.0 * quality ** 1.5
                else:
                    price = 4.5 + 9.5 * quality ** 1.5
                price = round(price * 2) / 2
                starter = k < {1: 1, 2: 4, 3: 4, 4: 2}[pos]
                p_start = 0.9 if starter else 0.2
                base_xg = {1: 0.002, 2: 0.04, 3: 0.12, 4: 0.3}[pos] * (0.5 + 1.5 * quality) * np.exp(att[t - 1])
                base_xa = {1: 0.01, 2: 0.06, 3: 0.12, 4: 0.12}[pos] * (0.5 + 1.5 * quality) * np.exp(att[t - 1])
                dc90 = {1: 1, 2: 10, 3: 9 + 4 * rng.random(), 4: 5}[pos]
                hist = []
                tot = dict(minutes=0, starts=0, goals_scored=0, assists=0, clean_sheets=0, goals_conceded=0,
                           saves=0, bonus=0, bps=0, yellow_cards=0, red_cards=0, defensive_contribution=0,
                           total_points=0)
                xg_tot = xa_tot = xgc_tot = 0.0
                for f in fixtures:
                    if not f["finished"] or t not in (f["team_h"], f["team_a"]):
                        continue
                    home = f["team_h"] == t
                    gf = f["team_h_score"] if home else f["team_a_score"]
                    ga = f["team_a_score"] if home else f["team_h_score"]
                    lf, la = lam(f["team_h"], f["team_a"]) if home else lam(f["team_h"], f["team_a"])[::-1]
                    started = rng.random() < p_start
                    mins = int(rng.choice([90, 90, 85, 75, 65])) if started else (int(rng.integers(5, 30)) if rng.random() < 0.3 else 0)
                    frac = mins / 90
                    xg = base_xg * frac * lf / 1.4; xa = base_xa * frac * lf / 1.4
                    g = int(rng.poisson(xg)); a = int(rng.poisson(xa))
                    cs = int(mins >= 60 and ga == 0)
                    sv = int(rng.poisson(3 * frac)) if pos == 1 else 0
                    dc = int(rng.poisson(dc90 * frac))
                    bonus = int(min(3, rng.poisson(0.3 + g + 0.5 * a)) if mins else 0)
                    yc = int(rng.random() < 0.08 * frac)
                    pts = (2 if mins >= 60 else 1 if mins else 0) + g * {1: 10, 2: 6, 3: 5, 4: 4}[pos] + 3 * a \
                        + cs * {1: 4, 2: 4, 3: 1, 4: 0}[pos] + bonus - yc
                    tot["minutes"] += mins; tot["starts"] += int(started); tot["goals_scored"] += g
                    tot["assists"] += a; tot["clean_sheets"] += cs; tot["goals_conceded"] += ga if mins else 0
                    tot["saves"] += sv; tot["bonus"] += bonus; tot["yellow_cards"] += yc
                    tot["defensive_contribution"] += dc; tot["total_points"] += pts
                    xg_tot += xg; xa_tot += xa; xgc_tot += la * frac
                    hist.append({"element": pid, "fixture": f["id"], "round": f["event"],
                                 "opponent_team": f["team_a"] if home else f["team_h"], "was_home": home,
                                 "minutes": mins, "starts": int(started), "total_points": pts,
                                 "value": int(price * 10), "kickoff_time": f["kickoff_time"]})
                status, chance, news = "a", None, ""
                r = rng.random()
                if r < 0.03:
                    status, chance, news = "i", 0, "Hamstring injury - Expected back 19 Dec"
                elif r < 0.06:
                    status, chance, news = "d", 50, "Knock - 50% chance of playing"
                elif r < 0.07:
                    status, chance, news = "i", 0, "Knee injury - Unknown return date"
                elements.append({
                    "id": pid, "web_name": f"{SHORT[t - 1].title()}{['GK', 'D', 'M', 'F'][pos - 1]}{k + 1}",
                    "first_name": "Synthetic", "second_name": f"Player{pid}", "team": t, "element_type": pos,
                    "now_cost": int(price * 10), "status": status, "chance_of_playing_next_round": chance,
                    "news": news, **tot, "expected_goals": f"{xg_tot:.2f}", "expected_assists": f"{xa_tot:.2f}",
                    "expected_goals_conceded": f"{xgc_tot:.2f}", "selected_by_percent": f"{rng.random() * 30:.1f}",
                    "form": "0.0", "penalties_order": None})
                histories[pid] = {"history": hist, "fixtures": []}
                pid += 1

    events = []
    for gw in range(1, 39):
        dl = start + timedelta(days=7 * (gw - 1)) - timedelta(hours=1, minutes=30)
        events.append({"id": gw, "name": f"Gameweek {gw}", "deadline_time": dl.isoformat().replace("+00:00", "Z"),
                       "finished": gw < NEXT_GW, "is_current": gw == NEXT_GW - 1, "is_next": gw == NEXT_GW})
    teams = [{"id": i + 1, "name": n, "short_name": SHORT[i], "strength": 3} for i, n in enumerate(TEAM_NAMES)]
    chips = [{"id": i + 1, "name": n, "number": 1 if s < 20 else 2, "start_event": s, "stop_event": e}
             for i, (n, s, e) in enumerate([("wildcard", 2, 19), ("freehit", 2, 19), ("bboost", 1, 19), ("3xc", 1, 19),
                                             ("wildcard", 20, 38), ("freehit", 20, 38), ("bboost", 20, 38), ("3xc", 20, 38)])]
    bootstrap = {"events": events, "teams": teams, "elements": elements, "chips": chips,
                 "element_types": [{"id": i, "singular_name_short": s} for i, s in
                                   [(1, "GKP"), (2, "DEF"), (3, "MID"), (4, "FWD")]]}

    def dump(name, obj):
        (out / name).write_text(json.dumps(obj))

    dump("bootstrap-static.json", bootstrap)
    dump("fixtures.json", fixtures)
    for i, h in histories.items():
        dump(f"element-summary_{i}.json", h)

    # ---------------------------------------------------------- a manager
    by_pos = {q: [e for e in elements if e["element_type"] == q] for q in ROSTER}
    squad, spend, per_team = [], 0, {}
    for q, n in [(1, 2), (2, 5), (3, 5), (4, 3)]:
        cand = sorted(by_pos[q], key=lambda e: (e["now_cost"] > 60 and q > 2, -e["total_points"]))
        picked = 0
        for e in cand[::3]:
            if picked == n:
                break
            if per_team.get(e["team"], 0) >= 3 or spend + e["now_cost"] > 1000 - 40 * (15 - len(squad) - 1):
                continue
            squad.append(e); spend += e["now_cost"]; per_team[e["team"]] = per_team.get(e["team"], 0) + 1
            picked += 1
    assert len(squad) == 15, len(squad)
    bank = 1000 - spend
    picks = {"active_chip": None, "entry_history": {"event": NEXT_GW - 1, "bank": bank, "value": spend},
             "picks": [{"element": e["id"], "position": i + 1, "multiplier": 1, "is_captain": i == 0,
                        "is_vice_captain": i == 1} for i, e in enumerate(squad)]}
    # Earlier squads: three transfers brought in squad members at GW3, GW6, GW9.
    # The in-cost is today's price, so selling prices match a squad with no log.
    squad_ids = [e["id"] for e in squad]
    swaps = []
    for gw_t, idx in ((3, 6), (6, 9), (9, 13)):
        inn = squad[idx]
        out_e = next(e for e in by_pos[inn["element_type"]]
                     if e["id"] not in squad_ids and e["id"] not in [o["id"] for _, _, o in swaps])
        swaps.append((gw_t, inn, out_e))
    transfers = [{"element_in": inn["id"], "element_in_cost": inn["now_cost"],
                  "element_out": out_e["id"], "element_out_cost": out_e["now_cost"],
                  "entry": ENTRY_ID, "event": gw_t, "time": f"2026-09-{gw_t:02d}T10:00:00Z"}
                 for gw_t, inn, out_e in swaps]

    live = {}
    for pid_h, h in histories.items():
        for row in h["history"]:
            gw_l = row["round"]
            cell = live.setdefault(gw_l, {}).setdefault(pid_h, {"total_points": 0, "minutes": 0})
            cell["total_points"] += row["total_points"]
            cell["minutes"] += row["minutes"]
    for gw_l in range(1, NEXT_GW):
        dump(f"event_{gw_l}_live.json", {"elements": [
            {"id": pid_l, "stats": stats} for pid_l, stats in sorted(live.get(gw_l, {}).items())]})

    weeks, total = [], 0
    for g in range(1, NEXT_GW):
        ids_g = list(squad_ids)
        for gw_t, inn, out_e in swaps:
            if g < gw_t:
                ids_g[ids_g.index(inn["id"])] = out_e["id"]
        if g < NEXT_GW - 1:
            dump(f"entry_{ENTRY_ID}_event_{g}_picks.json", {
                "active_chip": "3xc" if g == 8 else None,
                "entry_history": {"event": g, "bank": bank, "value": spend},
                "picks": [{"element": e, "position": i + 1,
                           "multiplier": (3 if g == 8 else 2) if i == 2 else (1 if i < 11 else 0),
                           "is_captain": i == 2, "is_vice_captain": i == 3} for i, e in enumerate(ids_g)]})
        pts_g = sum(live.get(g, {}).get(e, {}).get("total_points", 0) for e in ids_g[:11])
        pts_g += live.get(g, {}).get(ids_g[2], {}).get("total_points", 0)
        total += pts_g
        weeks.append({"event": g, "points": pts_g, "total_points": total, "overall_rank": 500000 - g * 1000,
                      "event_transfers": 1 if g in (3, 6, 9) else 0, "event_transfers_cost": 0,
                      "points_on_bench": 0})

    league_size = 12
    gaps = [-60, -35, -20, -8, -3, 4, 9, 15, 30, 55, 80]
    rows = [{"entry": ENTRY_ID, "entry_name": "Synthetic XI", "player_name": "Demo Manager", "total": total}]
    popular = sorted(elements, key=lambda e: -e["total_points"])
    for k, gap in enumerate(gaps):
        rid = 2001 + k
        rows.append({"entry": rid, "entry_name": f"Rival {k + 1}", "player_name": f"Rival Manager {k + 1}",
                     "total": total + gap})
        chosen = []
        for q, n in [(1, 2), (2, 5), (3, 5), (4, 3)]:
            pool = [e for e in popular if e["element_type"] == q][:12]
            weights = np.linspace(2.0, 0.5, len(pool)); weights /= weights.sum()
            chosen += [pool[j]["id"] for j in rng.choice(len(pool), size=n, replace=False, p=weights)]
        dump(f"entry_{rid}_event_{NEXT_GW - 1}_picks.json", {
            "active_chip": None, "entry_history": {"event": NEXT_GW - 1},
            "picks": [{"element": e, "position": i + 1,
                       "multiplier": 2 if i == 7 else (1 if i < 11 else 0),
                       "is_captain": i == 7, "is_vice_captain": i == 8} for i, e in enumerate(chosen)]})
        # Their season: your weekly scores, shifted so the totals end on the gap.
        n_weeks = len(weeks)
        shifts = [gap // n_weeks] * n_weeks
        shifts = [sh + (5 if j % 2 else -5) for j, sh in enumerate(shifts)]
        shifts[-1] += gap - sum(shifts)
        their_total, their_weeks = 0, []
        for w, sh in zip(weeks, shifts):
            their_total += w["points"] + sh
            their_weeks.append({**w, "points": w["points"] + sh, "total_points": their_total})
        dump(f"entry_{rid}.json", {"id": rid, "name": f"Rival {k + 1}", "player_first_name": "Rival",
                                   "player_last_name": f"Manager {k + 1}", "started_event": 1,
                                   "current_event": NEXT_GW - 1, "summary_overall_points": total + gap})
        dump(f"entry_{rid}_history.json", {"current": their_weeks,
                                           "chips": [{"name": "wildcard", "event": 4}] if k % 2 else []})
    rows.sort(key=lambda r: -r["total"])
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    your_rank = next(row["rank"] for row in rows if row["entry"] == ENTRY_ID)
    dump("leagues-classic_501_standings_page_standings-1.json", {
        "league": {"id": 501, "name": "Synthetic League"},
        "standings": {"has_next": False, "page": 1, "results": rows}})

    dump(f"entry_{ENTRY_ID}.json", {"id": ENTRY_ID, "name": "Synthetic XI", "player_first_name": "Demo",
                                    "player_last_name": "Manager", "started_event": 1,
                                    "current_event": NEXT_GW - 1, "last_deadline_bank": bank,
                                    "summary_overall_points": total,
                                    "leagues": {"classic": [
                                        {"id": 501, "name": "Synthetic League", "entry_rank": your_rank,
                                         "league_type": "x", "rank_count": league_size},
                                        {"id": 314, "name": "Overall", "entry_rank": 400000,
                                         "league_type": "s", "rank_count": 9000000}]}})
    dump(f"entry_{ENTRY_ID}_event_{NEXT_GW - 1}_picks.json", picks)
    dump(f"entry_{ENTRY_ID}_history.json", {"current": weeks, "chips": [{"name": "3xc", "event": 8}]})
    dump(f"entry_{ENTRY_ID}_transfers.json", transfers)
    return out


if __name__ == "__main__":
    print(generate(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fpl-demo"))
