"""Season-long chip planner.

The transfer optimizer looks ~6 gameweeks ahead, which is too short to place
chips well. Here we score every remaining gameweek for each chip with cheap,
interpretable proxies built from the projections, then pick the best
gameweek(s) for every chip you still hold, respecting the chip windows (first
set expires at the GW19 deadline) and one chip per gameweek:

  * Triple Captain : xPts of the best captain option that week (the extra 1x).
  * Bench Boost    : xPts of your bench that week; if a Wildcard is planned in
                     the 3 GWs before, the bench of a wildcard-built squad.
  * Free Hit       : best one-week squad under your budget minus the best XI
                     your current squad can field (big on blank gameweeks).
  * Wildcard       : how far the current squad is from the best squad over the
                     next 6 GWs, minus what ~1 FT/week would recover anyway.

Blank / double gameweeks are detected from the fixture list (fixtures with no
gameweek yet are reported as "unscheduled" and will create future doubles).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CHIP_NAMES
from .data import GameData
from .optimizer import best_squad_value, best_xi_points, select_pool
from .config import PlannerParams


@dataclass
class ChipCalendar:
    table: pd.DataFrame                 # per-GW scores
    plan: dict[str, int]                # chip_key@window -> gw
    notes: list[str]
    unscheduled: int


def gw_fixture_counts(data: GameData, gws: list[int]) -> pd.DataFrame:
    fx = data.fixtures[data.fixtures["event"].isin(gws)]
    cnt = pd.DataFrame(0, index=data.teams.index, columns=gws)
    for _, f in fx.iterrows():
        cnt.at[f["team_h"], int(f["event"])] += 1
        cnt.at[f["team_a"], int(f["event"])] += 1
    return cnt


def chip_calendar(data: GameData, ev: pd.DataFrame, squad: list[int], budget: float,
                  chips_available: list[tuple[str, int, int]], params: PlannerParams | None = None,
                  wc_window: int = 6, fixed: dict[str, int] | None = None,
                  horizon_gws: list[int] | None = None,
                  squads_by_gw: dict[int, list[int]] | None = None) -> ChipCalendar:
    """``fixed``/``horizon_gws`` come from the short-term optimizer: chips it plays
    inside its horizon are pinned there, chips it holds are placed after it.
    ``squads_by_gw`` lets each week be scored against the squad the plan will
    actually own then (the last planned squad is used beyond the horizon)."""
    pp = params or PlannerParams()
    gws = [g for g in ev.columns]
    players = data.players
    counts = gw_fixture_counts(data, gws)
    squads_by_gw = squads_by_gw or {}
    last = squads_by_gw[max(squads_by_gw)] if squads_by_gw else squad
    pool = select_pool(ev, players, list(set(squad) | set(last)), pp)
    rows = []
    for k, gw in enumerate(gws):
        col = ev[gw]
        sq = squads_by_gw.get(gw, last if squads_by_gw and gw > max(squads_by_gw) else squad)
        xi_pts, bench_pts, _ = best_xi_points(col, players, sq)
        eligible = col.loc[pool]
        cap_id = int(eligible.idxmax())
        fh_pts, _, _ = best_squad_value(col, players, budget, pool)
        allin_pts, _, allin_bench = best_squad_value(col, players, budget, pool, count_bench=True)
        win = gws[k:k + wc_window]
        sum_ev = ev[win].sum(axis=1)
        best_wc, _, _ = best_squad_value(sum_ev, players, budget, pool)
        cur_wc, _, _ = best_xi_points(sum_ev, players, sq)
        ft_recovery = 1.2 * len(win)            # what normal FTs would claw back
        rows.append({
            "gw": gw,
            "doubles": int((counts[gw] >= 2).sum()),
            "blanks": int((counts[gw] == 0).sum()),
            "tc_player": data.name(cap_id), "tc_gain": float(col[cap_id]),
            "bb_gain": bench_pts, "bb_gain_after_wc": allin_bench,
            "fh_gain": max(0.0, fh_pts - xi_pts),
            "wc_gain": max(0.0, best_wc - cur_wc - ft_recovery),
        })
    table = pd.DataFrame(rows).set_index("gw")

    # ------------------------------------------------------- assign chips
    notes = []
    plan: dict[str, int] = {}
    windows = sorted({(s, e) for _, s, e in chips_available})
    for s, e in windows:
        held = [c for c, cs, ce in chips_available if (cs, ce) == (s, e)]
        wgws = [g for g in gws if s <= g <= e]
        if not wgws or not held:
            continue
        best, best_val = None, -1.0
        fixed = fixed or {}
        horizon = set(horizon_gws or [])
        options = []
        for chip in held:
            if chip in fixed and s <= fixed[chip] <= e:
                options.append([fixed[chip]])
            else:
                later = [g for g in wgws if g not in horizon]
                options.append(later or wgws)
        # Exhaustive search over assignments (<= 4 chips, <= ~20 GWs).
        for combo in itertools.product(*options):
            if len(set(combo)) < len(combo):
                continue
            a = dict(zip(held, combo))
            val = 0.0
            for chip, g in a.items():
                r = table.loc[g]
                if chip == "3xc":
                    val += r["tc_gain"]
                elif chip == "freehit":
                    val += r["fh_gain"]
                    if "wildcard" in a and a["wildcard"] in (g - 1, g + 1):
                        val -= r["fh_gain"] * 0.5   # FH next to a WC wastes one of them
                elif chip == "wildcard":
                    val += r["wc_gain"]
                elif chip == "bboost":
                    wc_before = "wildcard" in a and 0 < g - a["wildcard"] <= 3
                    val += r["bb_gain_after_wc"] if wc_before else r["bb_gain"]
            if val > best_val:
                best, best_val = a, val
        for chip, g in (best or {}).items():
            plan[f"{chip}@{s}-{e}"] = g
        left = e - gws[0] + 1
        if e <= 19 and left <= 6:
            names = ", ".join(CHIP_NAMES[c] for c in held)
            notes.append(f"First-half chips still held ({names}) expire at the GW{e} deadline: "
                         f"{left} gameweek(s) left. Unused chips do not roll over.")
    if (table["doubles"] == 0).all() and len(gws) > 8:
        notes.append("No double gameweeks are scheduled yet. Bench Boost / Triple Captain "
                     "second-half picks are provisional until cup rounds create doubles.")
    unscheduled = int(data.fixtures["event"].isna().sum())
    if unscheduled:
        notes.append(f"{unscheduled} fixture(s) have no gameweek yet (postponed). They will be "
                     "rescheduled into double gameweeks, prime Bench Boost / Triple Captain targets.")
    return ChipCalendar(table=table.round(2), plan=plan, notes=notes, unscheduled=unscheduled)
