"""Team rating out of 100, scored with this planner's own projections.

The team rating is a weighted view of the next five gameweeks. The gameweek
rating is the same idea for one week. 100 means the best 15 the optimizer can
buy with your squad value (bank plus the current prices of the players you
hold). Your score is the best XI and captain from the 15 you already own.

Nearer weeks count more: the weights are 5, 4, 3, 2, 1. A leak is a starter
whose expected points a same-position replacement would beat, sold at your
selling price and still inside the three-per-club limit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import MAX_PER_TEAM, SQUAD_SIZE, PlannerParams
from .optimizer import _xi_from_squad, best_fixed_squad, best_squad_value, best_xi_points, select_pool

# Heavier on the gameweek you are about to play. Extra weeks reuse the last step.
WEEK_WEIGHTS = (5, 4, 3, 2, 1)


@dataclass
class WeekRating:
    gw: int
    xpts: float
    ceiling: float
    rating: int
    captain: int


@dataclass
class Leak:
    out_id: int
    in_id: int
    gain: float          # weighted points per week, before captaincy


@dataclass
class TeamRating:
    rating: int
    xpts: float          # weighted points per week, XI + captain
    ceiling: float
    weeks: list[WeekRating]
    leaks: list[Leak] = field(default_factory=list)
    squad_value: float = 0.0
    weights: list[int] = field(default_factory=list)


def week_weights(n: int) -> np.ndarray:
    """Normalised weights for ``n`` gameweeks, nearer weeks first."""
    if n <= 0:
        return np.array([])
    raw = [WEEK_WEIGHTS[min(i, len(WEEK_WEIGHTS) - 1)] for i in range(n)]
    w = np.asarray(raw, float)
    return w / w.sum()


def _weighted(scores: list[float], weights: np.ndarray) -> float:
    return float(np.dot(scores, weights))


def _as_rating(score: float, ceiling: float) -> int:
    if ceiling <= 1e-6:
        return 0
    return int(round(100 * min(score, ceiling) / ceiling))


def _squad_points(ev: pd.DataFrame, players: pd.DataFrame, squad: list[int]) -> list[tuple[float, int]]:
    out = []
    for gw in ev.columns:
        pts, _, cap = best_xi_points(ev[gw], players, squad)
        out.append((pts, cap))
    return out


def _leaks(ev: pd.DataFrame, players: pd.DataFrame, squad: list[int], bank: float,
           selling_price: dict[int, float], weights: np.ndarray, lineup: list[int],
           limit: int = 5) -> list[Leak]:
    """Starters a same-position player would beat, bought with that player's sale."""
    owned = set(squad)
    proj = pd.Series(ev.to_numpy(float) @ weights, index=ev.index)
    clubs: dict[int, int] = {}
    for pid in squad:
        club = int(players.loc[pid, "team"])
        clubs[club] = clubs.get(club, 0) + 1
    found = []
    for pid in lineup:
        pos = int(players.loc[pid, "element_type"])
        club = int(players.loc[pid, "team"])
        funds = float(bank) + float(selling_price.get(pid, players.loc[pid, "price"]))
        clubs[club] -= 1
        best_in, best_gain = None, 0.0
        mine = float(proj.get(pid, 0.0))
        for cand in proj.index:
            if int(cand) in owned or int(players.loc[cand, "element_type"]) != pos:
                continue
            if float(players.loc[cand, "price"]) > funds + 1e-6:
                continue
            their_club = int(players.loc[cand, "team"])
            if clubs.get(their_club, 0) >= MAX_PER_TEAM:
                continue
            gain = float(proj[cand]) - mine
            if gain > best_gain + 1e-9:
                best_gain, best_in = gain, int(cand)
        clubs[club] += 1
        if best_in is not None and best_gain >= 0.2:
            found.append(Leak(out_id=int(pid), in_id=best_in, gain=round(best_gain, 2)))
    found.sort(key=lambda leak: -leak.gain)
    return found[:limit]


def rate_team(ev: pd.DataFrame, players: pd.DataFrame, squad: list[int], bank: float,
              selling_price: dict[int, float] | None = None, time_limit: float = 10.0) -> TeamRating:
    """Rate ``squad`` against the best 15 ``bank`` plus its market value can buy.

    ``ev`` is players x gameweeks, already cut to the weeks that should count.
    """
    selling_price = selling_price or {}
    gws = list(ev.columns)
    weights = week_weights(len(gws))
    raw_weights = [WEEK_WEIGHTS[min(i, len(WEEK_WEIGHTS) - 1)] for i in range(len(gws))]
    value = float(bank) + float(sum(float(players.loc[pid, "price"]) for pid in squad))
    user = _squad_points(ev, players, squad)
    user_avg = _weighted([pts for pts, _ in user], weights)

    pool = select_pool(ev, players, squad, PlannerParams())
    _, ceil_squad = best_fixed_squad(ev, players, value, pool, weights=list(weights), time_limit=time_limit)
    if len(ceil_squad) == SQUAD_SIZE:
        ceil_weeks = [pts for pts, _ in _squad_points(ev, players, ceil_squad)]
    else:
        ceil_weeks = [pts for pts, _ in user]
    ceil_weeks = [max(c, u[0]) for c, u in zip(ceil_weeks, user)]
    ceil_avg = max(_weighted(ceil_weeks, weights), user_avg)

    weeks = []
    for i, gw in enumerate(gws):
        week_pts, week_squad, _ = best_squad_value(ev[gw], players, value, pool, time_limit=time_limit)
        ceiling = user[i][0]
        if len(week_squad) == SQUAD_SIZE:
            ceiling = max(ceiling, week_pts, ceil_weeks[i])
        weeks.append(WeekRating(
            gw=int(gw), xpts=round(user[i][0], 1), ceiling=round(ceiling, 1),
            rating=_as_rating(user[i][0], ceiling), captain=user[i][1]))

    lineup = _xi_from_squad(ev[gws[0]], players, squad)[0] if gws else []
    leaks = _leaks(ev, players, squad, bank, selling_price, weights, lineup) if lineup else []
    return TeamRating(
        rating=_as_rating(user_avg, ceil_avg), xpts=round(user_avg, 1), ceiling=round(ceil_avg, 1),
        weeks=weeks, leaks=leaks, squad_value=round(value, 1), weights=raw_weights)
