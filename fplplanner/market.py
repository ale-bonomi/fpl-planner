"""Turn a match's closing lines into expected goals for each team.

The Asian handicap fixes the gap between the two teams. The over/under 2.5
line fixes their sum. Home, draw and away prices are not required. Team
over/under lines are not in the feeds this uses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

# Football-data names that differ from the FPL names in the vaastav files.
TEAM_NAMES = {
    "Man United": "Man Utd",
    "Tottenham": "Spurs",
}

_GOALS = np.arange(0, 15)


def devig(price_a: float, price_b: float) -> tuple[float, float]:
    """Remove the margin from a two-way price."""
    inv_a, inv_b = 1.0 / price_a, 1.0 / price_b
    total = inv_a + inv_b
    return inv_a / total, inv_b / total


def _joint(lam_home: float, lam_away: float) -> np.ndarray:
    home = poisson.pmf(_GOALS, lam_home)
    away = poisson.pmf(_GOALS, lam_away)
    return home[:, None] * away[None, :]


def _cover(joint: np.ndarray, line: float) -> tuple[float, float, float]:
    margin = _GOALS[:, None] - _GOALS[None, :] + line
    won = float(joint[margin > 1e-9].sum())
    lost = float(joint[margin < -1e-9].sum())
    pushed = float(joint[np.isclose(margin, 0)].sum())
    return won, lost, pushed


def _cover_probability(lam_home: float, lam_away: float, line: float) -> float:
    """Probability the home handicap price is quoting.

    A half-goal line cannot be refunded. An integer line is refunded on a push,
    so the price is conditional on someone covering. A quarter-goal line is half
    of each neighbouring line.
    """
    ticks = int(round(line * 4))
    kind = ticks % 4
    joint = _joint(lam_home, lam_away)
    if kind == 2:
        won, _, _ = _cover(joint, line)
        return won
    if kind == 0:
        won, lost, _ = _cover(joint, line)
        return won / (won + lost) if won + lost else 0.5
    return 0.5 * (
        _cover_probability(lam_home, lam_away, line - 0.25)
        + _cover_probability(lam_home, lam_away, line + 0.25)
    )


def _total_goals(over_probability: float) -> float:
    """Match expected goals whose Poisson chance of 3+ equals the over price."""
    low, high = 0.2, 6.5
    for _ in range(40):
        mid = (low + high) / 2
        if float(poisson.sf(2, mid)) < over_probability:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def fit_expected_goals(line: float, home_price: float, away_price: float,
                       over_price: float, under_price: float) -> tuple[float, float]:
    """Home and away expected goals from one handicap and one 2.5 line."""
    cover, _ = devig(home_price, away_price)
    over, _ = devig(over_price, under_price)
    total = _total_goals(over)
    best_gap = None
    best = (total / 2, total / 2)
    for lam_home in np.linspace(0.05, max(total - 0.05, 0.06), 50):
        lam_away = total - lam_home
        gap = abs(_cover_probability(float(lam_home), float(lam_away), line) - cover)
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best = (float(lam_home), float(lam_away))
    return best


def closing_lambdas(path: Path | str) -> pd.DataFrame:
    """One row per match: FPL team names and closing-line expected goals."""
    frame = pd.read_csv(path)
    rows = []
    for match in frame.to_dict("records"):
        lam_home, lam_away = fit_expected_goals(
            float(match["AHCh"]),
            float(match["AvgCAHH"]), float(match["AvgCAHA"]),
            float(match["AvgC>2.5"]), float(match["AvgC<2.5"]),
        )
        rows.append({
            "home": TEAM_NAMES.get(match["HomeTeam"], match["HomeTeam"]),
            "away": TEAM_NAMES.get(match["AwayTeam"], match["AwayTeam"]),
            "lam_home": lam_home,
            "lam_away": lam_away,
        })
    return pd.DataFrame(rows)
