"""Team attack / defence ratings and per-fixture expected goals.

Model: goals for team i at home vs j ~ Poisson(exp(mu + home + att_i + def_j)),
away goals ~ Poisson(exp(mu + att_j + def_i)). Ratings are fitted by penalised
maximum likelihood on finished fixtures (recent games weighted more), then
blended with an xG-based estimate built from player-level FPL expected stats,
which is far less noisy than goals early in the season.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import ModelParams


@dataclass
class TeamRatings:
    mu: float
    home: float
    att: pd.Series   # log attack rating, index team id (higher = scores more)
    dfn: pd.Series   # log defence rating (higher = concedes more)

    def expected_goals(self, home_team: int, away_team: int) -> tuple[float, float]:
        lh = np.exp(self.mu + self.home + self.att[home_team] + self.dfn[away_team])
        la = np.exp(self.mu + self.att[away_team] + self.dfn[home_team])
        return float(lh), float(la)

    def avg_for(self, team: int) -> float:
        """Expected goals scored vs an average opponent, averaged home/away."""
        return float(np.exp(self.mu + self.att[team]) * (1 + np.exp(self.home)) / 2)

    def avg_against(self, team: int) -> float:
        return float(np.exp(self.mu + self.dfn[team]) * (1 + np.exp(self.home)) / 2)


# Recent matches pulled toward the season rating. Six games is half the weight.
# ``with_form`` is kept for experiments. The live projector does not call it:
# on 2024/25 and 2025/26 goals from GW8 it raised error and lowered correlation.
FORM_MATCHES = 6
FORM_PRIOR = 6

# Per-match team xG, fitted the same way as goals, against the goals fit.
# Used when every player who has played is in the histories. Otherwise the
# season-total proxy below is used, because a top-150 download understates xG.
XG_FIT_WEIGHT = 0.8


def with_form(ratings: TeamRatings, fixtures: pd.DataFrame, matches: int = FORM_MATCHES) -> TeamRatings:
    """Shift attack and defence toward the last few results.

    The season fit already discounts old games a little. This adds the thing
    that discount misses: a side that has suddenly started scoring, or
    shipping goals, moves before a full season of results has caught up.
    """
    done = fixtures[fixtures["finished"].fillna(False) & fixtures["team_h_score"].notna()]
    done = done.sort_values("event" if "event" in done.columns else "id")
    scored: dict[int, list[float]] = {int(t): [] for t in ratings.att.index}
    conceded: dict[int, list[float]] = {int(t): [] for t in ratings.att.index}
    for row in done.itertuples(index=False):
        home, away = int(row.team_h), int(row.team_a)
        if home not in scored or away not in scored:
            continue
        scored[home].append(float(row.team_h_score))
        conceded[home].append(float(row.team_a_score))
        scored[away].append(float(row.team_a_score))
        conceded[away].append(float(row.team_h_score))

    att = ratings.att.copy().astype(float)
    dfn = ratings.dfn.copy().astype(float)
    for team in att.index:
        recent_for = scored[int(team)][-matches:]
        recent_against = conceded[int(team)][-matches:]
        n = len(recent_for)
        if n == 0:
            continue
        weight = n / (n + FORM_PRIOR)
        att[team] = att[team] + weight * _log_ratio(float(np.mean(recent_for)), ratings.avg_for(int(team)))
        dfn[team] = dfn[team] + weight * _log_ratio(float(np.mean(recent_against)), ratings.avg_against(int(team)))
    att = att - att.mean()
    dfn = dfn - dfn.mean()
    return TeamRatings(ratings.mu, ratings.home, att, dfn)


def _log_ratio(recent: float, usual: float) -> float:
    recent = float(np.clip(recent, 0.25, 3.5))
    usual = float(np.clip(usual, 0.25, 3.5))
    return float(np.log(recent / usual))


def difficulty(edge: float) -> int:
    """1 is the easiest fixture, 5 the hardest, from expected goals for minus against."""
    if edge >= 0.70:
        return 1
    if edge >= 0.25:
        return 2
    if edge >= -0.25:
        return 3
    if edge >= -0.70:
        return 4
    return 5


def fixture_edge(ratings: TeamRatings, team: int, opponent: int, at_home: bool) -> float:
    """Expected goals for ``team`` minus expected goals against, in this venue."""
    if at_home:
        scored, conceded = ratings.expected_goals(int(team), int(opponent))
    else:
        conceded, scored = ratings.expected_goals(int(opponent), int(team))
    return scored - conceded


def _fit_goals(fixtures: pd.DataFrame, team_ids: list[int], p: ModelParams):
    done = fixtures[fixtures["finished"] & fixtures["team_h_score"].notna()]
    n = len(team_ids)
    idx = {t: k for k, t in enumerate(team_ids)}
    if len(done) == 0:
        return np.log(1.35), 0.2, np.zeros(n), np.zeros(n)
    h = done["team_h"].map(idx).to_numpy()
    a = done["team_a"].map(idx).to_numpy()
    gh = done["team_h_score"].astype(float).to_numpy()
    ga = done["team_a_score"].astype(float).to_numpy()
    latest = done["event"].max()
    w = p.team_time_decay ** (latest - done["event"].to_numpy())

    def nll(theta):
        mu, home = theta[0], theta[1]
        att, dfn = theta[2:2 + n], theta[2 + n:]
        lh = mu + home + att[h] + dfn[a]
        la = mu + att[a] + dfn[h]
        eh, ea = np.exp(lh), np.exp(la)
        ll = w * (gh * lh - eh) + w * (ga * la - ea)
        pen = p.team_ridge * (np.sum(att ** 2) + np.sum(dfn ** 2))
        # gradient
        rh, ra = w * (gh - eh), w * (ga - ea)
        g = np.zeros_like(theta)
        g[0] = -(rh.sum() + ra.sum())
        g[1] = -rh.sum()
        ga_ = np.zeros(n); gd_ = np.zeros(n)
        np.add.at(ga_, h, rh); np.add.at(ga_, a, ra)
        np.add.at(gd_, a, rh); np.add.at(gd_, h, ra)
        g[2:2 + n] = -ga_ + 2 * p.team_ridge * att
        g[2 + n:] = -gd_ + 2 * p.team_ridge * dfn
        return -ll.sum() + pen, g

    theta0 = np.zeros(2 + 2 * n)
    theta0[0] = np.log(max(np.r_[gh, ga].mean(), 0.5))
    res = minimize(nll, theta0, jac=True, method="L-BFGS-B")
    th = res.x
    return th[0], th[1], th[2:2 + n], th[2 + n:]


def _histories_cover_squad(players: pd.DataFrame, histories: dict | None) -> bool:
    """True when every player who has already played is in the download.

    ``fetch_histories`` usually keeps the top 150. Summing only those matches
    would treat the rest of the squad as having no xG.
    """
    if not histories:
        return False
    minutes = pd.to_numeric(players["minutes"], errors="coerce").fillna(0)
    played = [int(i) for i in players.index[minutes > 0]]
    if not played:
        return False
    have = {int(k) for k in histories}
    return all(i in have for i in played)


def _xg_fixtures_from_histories(players: pd.DataFrame, fixtures: pd.DataFrame,
                                histories: dict | None) -> pd.DataFrame | None:
    """Finished fixtures whose scores are the sum of player expected goals.

    Returns None when the histories cannot support that sum. The caller then
    uses the season-total proxy instead of fitting a short squad.
    """
    if not _histories_cover_squad(players, histories) or "id" not in fixtures.columns:
        return None
    rows = []
    for summ in histories.values():
        for match in (summ or {}).get("history") or []:
            fix = match.get("fixture")
            raw = match.get("expected_goals")
            if fix is None or raw is None or raw == "":
                continue
            try:
                xg = float(raw)
            except (TypeError, ValueError):
                continue
            rows.append((int(fix), bool(match.get("was_home")), xg))
    if not rows:
        return None
    part = pd.DataFrame(rows, columns=["id", "was_home", "xg"])
    if float(part["xg"].sum()) <= 0:
        return None
    wide = part.groupby(["id", "was_home"])["xg"].sum().unstack(fill_value=0.0)
    wide = wide.rename(columns={True: "xg_h", False: "xg_a", 1: "xg_h", 0: "xg_a"})
    done = fixtures[fixtures["finished"].fillna(False)].copy()
    if done.empty:
        return None
    done = done.merge(wide, left_on="id", right_index=True, how="left")
    done["team_h_score"] = done["xg_h"] if "xg_h" in done.columns else 0.0
    done["team_a_score"] = done["xg_a"] if "xg_a" in done.columns else 0.0
    done["team_h_score"] = pd.to_numeric(done["team_h_score"], errors="coerce").fillna(0.0)
    done["team_a_score"] = pd.to_numeric(done["team_a_score"], errors="coerce").fillna(0.0)
    done["finished"] = True
    return done


def _xg_ratings(players: pd.DataFrame, fixtures: pd.DataFrame, team_ids: list[int]):
    """Log attack/defence ratios from season-total FPL expected stats.

    Defence uses the most-used player's expected goals conceded. That is a
    fallback for when per-match xG is not available for the whole squad.
    """
    done = fixtures[fixtures["finished"]]
    games = pd.concat([done["team_h"], done["team_a"]]).value_counts()
    if games.sum() == 0 or players["expected_goals"].fillna(0).sum() == 0:
        return None
    xg_for = players.groupby("team")["expected_goals"].sum()
    # Team xGA per 90: from the most-used player of each team (on pitch most often).
    top = players.sort_values("minutes", ascending=False).groupby("team").head(1).set_index("team")
    xga90 = (top["expected_goals_conceded"] / (top["minutes"].clip(lower=1) / 90.0))
    att, dfn = [], []
    for t in team_ids:
        g = max(games.get(t, 0), 1)
        att.append(xg_for.get(t, 0) / g)
        dfn.append(xga90.get(t, np.nan))
    att = np.asarray(att, float); dfn = np.asarray(dfn, float)
    dfn = np.where(np.isfinite(dfn) & (dfn > 0), dfn, np.nanmean(dfn[dfn > 0]) if np.any(dfn > 0) else 1.3)
    att = np.where(att > 0, att, att[att > 0].mean() if np.any(att > 0) else 1.3)
    return np.log(att / att.mean()), np.log(dfn / dfn.mean())


def _blend(weight: float, xg_theta, goals_theta):
    return weight * np.asarray(xg_theta, float) + (1 - weight) * np.asarray(goals_theta, float)


def fit_team_ratings(players: pd.DataFrame, teams: pd.DataFrame, fixtures: pd.DataFrame,
                     p: ModelParams | None = None, histories: dict | None = None) -> TeamRatings:
    p = p or ModelParams()
    team_ids = list(teams.index)
    mu, home, att_g, dfn_g = _fit_goals(fixtures, team_ids, p)
    xg_fx = _xg_fixtures_from_histories(players, fixtures, histories)
    if xg_fx is not None:
        mu_x, home_x, att_x, dfn_x = _fit_goals(xg_fx, team_ids, p)
        mu = float(_blend(XG_FIT_WEIGHT, mu_x, mu))
        home = float(_blend(XG_FIT_WEIGHT, home_x, home))
        att = _blend(XG_FIT_WEIGHT, att_x, att_g)
        dfn = _blend(XG_FIT_WEIGHT, dfn_x, dfn_g)
    else:
        xg = _xg_ratings(players, fixtures, team_ids)
        if xg is not None:
            n_done = int(fixtures["finished"].sum())
            # xG weight is high early in the season, settles at team_xg_weight.
            w = max(p.team_xg_weight, 1 - n_done / 200)
            att = w * xg[0] + (1 - w) * att_g
            dfn = w * xg[1] + (1 - w) * dfn_g
        else:
            att, dfn = att_g, dfn_g
    att = att - att.mean()
    dfn = dfn - dfn.mean()
    return TeamRatings(mu=float(mu), home=float(home),
                       att=pd.Series(att, index=team_ids), dfn=pd.Series(dfn, index=team_ids))
