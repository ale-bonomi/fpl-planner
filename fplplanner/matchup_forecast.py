"""Points forecast for one fixture.

Recent matches are weighted more than older ones. Expected goals for the
fixture come from the closing handicap and the over/under 2.5 line, and a
player's rates are scaled by how that compares with the matches the rates
were taken from. Defensive actions and saves scale with expected goals against.

``pred_base`` is the current projector's approach on the same rows: season-long
rates, team ratings fitted from earlier results, and defensive actions that do
not move with the opponent. Minutes use the same recent-match weights in both,
because the live projector already does that when it has a player's history.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEF, FWD, GKP, MID, ModelParams, Scoring
from .projections import _expected_floor_div, _price_prior, _prob_at_least
from .team_strength import TeamRatings, _fit_goals

POS = {"GKP": GKP, "GK": GKP, "DEF": DEF, "MID": MID, "FWD": FWD}
DECAY = 0.8
MULT_LIMIT = (0.5, 2.0)
MIN_MATCHES = 3


@dataclass
class _State:
    matches: float = 0.0
    minutes: float = 0.0
    starts: float = 0.0
    start_minutes: float = 0.0
    start_60: float = 0.0
    sub_apps: float = 0.0
    xg: float = 0.0
    xa: float = 0.0
    saves: float = 0.0
    xgc: float = 0.0
    bonus: float = 0.0
    yellow: float = 0.0
    red: float = 0.0
    pens: float = 0.0
    own_goals: float = 0.0
    actions: float = 0.0
    lam_for: float = 0.0
    lam_against: float = 0.0

    def add_match(self, row, decay: float, lam_for: float, lam_against: float) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) * decay)
        minutes = float(row.minutes)
        started = float(row.starts) > 0
        self.matches += 1
        self.minutes += minutes
        self.starts += float(started)
        self.xg += float(row.expected_goals)
        self.xa += float(row.expected_assists)
        self.saves += float(row.saves)
        self.xgc += float(row.expected_goals_conceded)
        self.bonus += float(row.bonus)
        self.yellow += float(row.yellow_cards)
        self.red += float(row.red_cards)
        self.pens += float(row.penalties_missed)
        self.own_goals += float(row.own_goals)
        self.actions += float(row.defensive_contribution)
        self.lam_for += lam_for
        self.lam_against += lam_against
        if started:
            self.start_minutes += minutes
            self.start_60 += float(minutes >= 60)
        elif minutes > 0:
            self.sub_apps += 1


def scoring_for_past_season() -> Scoring:
    """2024/25 and 2025/26 scoring. Goalkeepers still scored 6 for a goal."""
    rules = Scoring()
    rules.goal = {GKP: 6, DEF: 6, MID: 5, FWD: 4}
    return rules


def _ratings(fixtures: pd.DataFrame, teams: list[str]) -> TeamRatings:
    if fixtures.empty:
        zeros = pd.Series(0.0, index=teams)
        return TeamRatings(mu=float(np.log(1.35)), home=0.2, att=zeros, dfn=zeros.copy())
    mu, home, att, dfn = _fit_goals(fixtures, teams, ModelParams())
    att = att - att.mean()
    dfn = dfn - dfn.mean()
    return TeamRatings(float(mu), float(home), pd.Series(att, index=teams), pd.Series(dfn, index=teams))


def _fixture_table(players: pd.DataFrame) -> pd.DataFrame:
    home = players.loc[players["was_home"], ["fixture", "team", "GW"]].drop_duplicates("fixture")
    away = players.loc[~players["was_home"], ["fixture", "team"]].drop_duplicates("fixture")
    table = home.rename(columns={"team": "home"}).merge(
        away.rename(columns={"team": "away"}), on="fixture", how="inner")
    return table


def _attach_context(players: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    fixtures = _fixture_table(players)
    merged = fixtures.merge(market, on=["home", "away"], how="left")
    home_for = merged.set_index("fixture")["lam_home"]
    away_for = merged.set_index("fixture")["lam_away"]
    opponent = {}
    for fixture, home, away in zip(merged["fixture"], merged["home"], merged["away"]):
        opponent[(int(fixture), home)] = away
        opponent[(int(fixture), away)] = home
    out = players.copy()
    out["lam_for"] = np.where(out["was_home"], out["fixture"].map(home_for), out["fixture"].map(away_for))
    out["lam_against"] = np.where(out["was_home"], out["fixture"].map(away_for), out["fixture"].map(home_for))
    out["opponent_name"] = [opponent[(int(f), t)] for f, t in zip(out["fixture"], out["team"])]
    return out


def _priors(history: pd.DataFrame, upcoming: pd.DataFrame, params: ModelParams) -> dict[str, pd.Series]:
    columns = ["minutes", "expected_goals", "expected_assists", "bonus", "saves",
               "defensive_contribution", "yellow_cards", "red_cards"]
    totals = history.groupby("element")[columns].sum() if len(history) else pd.DataFrame(columns=columns)
    info = upcoming.drop_duplicates("element").set_index("element")[["price", "element_type"]]
    frame = info.copy()
    for col in columns:
        if col in totals.columns:
            frame[col] = pd.to_numeric(totals[col].reindex(frame.index), errors="coerce").fillna(0.0)
        else:
            frame[col] = 0.0
    priors = {}
    for col in columns[1:]:
        n90 = frame["minutes"] / 90.0
        raw = (frame[col] / n90.replace(0, np.nan)).fillna(0.0)
        priors[col] = _price_prior(frame, raw, frame["minutes"], params)
    return priors


def _clip_mult(today: float, usual: float, matches: float) -> float:
    if matches < MIN_MATCHES or usual <= 0.05:
        return 1.0
    return float(np.clip(today / usual, *MULT_LIMIT))


def _playing_time(state: _State, price: float, params: ModelParams) -> dict[str, float]:
    prior_start = float(np.clip(0.15 + 0.07 * (price - 4.5), 0.08, 0.8))
    p_start = (state.starts + prior_start * params.k_start) / (state.matches + params.k_start)
    if state.starts > 0:
        mps = float(np.clip(state.start_minutes / state.starts - 3, 30, 90))
        q60 = float(np.clip(state.start_60 / state.starts, 0.3, 0.97))
    else:
        mps, q60 = 72.0, 0.7
    if state.matches > 0:
        p_sub = float(np.clip((state.sub_apps / state.matches) * (1 - p_start), 0, 0.6))
    else:
        p_sub = 0.02 * (1 - p_start)
    return {"p_start": float(p_start), "q60": q60, "mps": mps, "p_sub": p_sub, "sub_mins": params.sub_minutes}


def _per90(total: float, minutes: float, prior: float, k: float) -> float:
    n90 = minutes / 90.0
    return (total + prior * k) / (n90 + k)


def _score(row, rates: _State, minutes_state: _State, priors: dict[str, pd.Series],
           params: ModelParams, scoring: Scoring, lam_for: float, lam_against: float,
           att_mult: float, opp_mult: float, scale_defcon: bool, use_xgc_saves: bool) -> float:
    element = int(row.element)
    pos = int(row.element_type)
    played = _playing_time(minutes_state, float(row.price), params)
    p_start, q60, mps = played["p_start"], played["q60"], played["mps"]
    p_sub = played["p_sub"]
    p60 = p_start * q60
    p_any = float(np.clip(p_start + p_sub, 0, 1))
    frac = (p_start * mps + p_sub * played["sub_mins"]) / 90.0
    on_frac = mps / 90.0

    def prior(col: str) -> float:
        series = priors[col]
        return float(series[element]) if element in series.index else 0.0

    xg90 = _per90(rates.xg, rates.minutes, prior("expected_goals"), params.k_xg)
    xa90 = _per90(rates.xa, rates.minutes, prior("expected_assists"), params.k_xa)
    bonus90 = _per90(rates.bonus, rates.minutes, prior("bonus"), params.k_bonus)
    saves90 = _per90(rates.saves, rates.minutes, prior("saves"), params.k_saves) if pos == GKP else 0.0
    yc90 = _per90(rates.yellow, rates.minutes, prior("yellow_cards"), params.k_cards)
    rc90 = _per90(rates.red, rates.minutes, prior("red_cards"), params.k_cards * 3)
    act90 = _per90(rates.actions, rates.minutes, prior("defensive_contribution"), params.k_defcon)
    pens90 = rates.pens / (rates.minutes / 90.0) if rates.minutes else 0.0
    own90 = rates.own_goals / (rates.minutes / 90.0) if rates.minutes else 0.0

    app = p60 * scoring.appearance_60 + (p_any - p60) * scoring.appearance_lt60
    goals = xg90 * frac * att_mult * scoring.goal[pos]
    assists = xa90 * frac * att_mult * scoring.assist
    clean = p60 * np.exp(-lam_against * on_frac) * scoring.clean_sheet[pos]
    conceded = p_start * float(_expected_floor_div(np.array([lam_against * on_frac]), 2)[0]) * scoring.goals_conceded_per_2[pos]
    if pos == GKP and use_xgc_saves and rates.xgc > 1:
        save_mean = (rates.saves / rates.xgc) * lam_against * on_frac
    else:
        save_mean = saves90 * on_frac * (opp_mult if pos == GKP else 0.0)
    save_pts = p_start * float(_expected_floor_div(np.array([max(save_mean, 0.0)]), 3)[0]) * scoring.saves_per_3
    threshold = scoring.defcon_threshold.get(pos)
    if threshold and scoring.defcon_points:
        mean_actions = max(act90 * on_frac * (opp_mult if scale_defcon else 1.0), 1e-6)
        defcon = p_start * float(_prob_at_least(np.array([mean_actions]), int(threshold), params.defcon_dispersion)[0]) * scoring.defcon_points
    else:
        defcon = 0.0
    bonus = bonus90 * frac * ((1 - params.bonus_attack_share) + params.bonus_attack_share * att_mult)
    cards = frac * (yc90 * scoring.yellow + rc90 * scoring.red)
    return float(app + goals + assists + clean + conceded + save_pts + defcon + bonus + cards
                 + frac * pens90 * -2 + frac * own90 * -2)


def _resolved_lambdas(match, ratings: TeamRatings) -> tuple[float, float, float, float]:
    """Market and fitted (for, against) for the player's team."""
    if match.was_home:
        home, away = match.team, match.opponent_name
    else:
        home, away = match.opponent_name, match.team
    lam_home, lam_away = ratings.expected_goals(home, away)
    if match.was_home:
        fitted_for, fitted_against = lam_home, lam_away
    else:
        fitted_for, fitted_against = lam_away, lam_home
    if pd.notna(match.lam_for):
        market_for, market_against = float(match.lam_for), float(match.lam_against)
    else:
        market_for, market_against = fitted_for, fitted_against
    return market_for, market_against, fitted_for, fitted_against


def forecast(players: pd.DataFrame, market: pd.DataFrame,
             scoring: Scoring | None = None, params: ModelParams | None = None) -> pd.DataFrame:
    """Predict every player-fixture from earlier gameweeks only."""
    scoring = scoring or scoring_for_past_season()
    params = params or ModelParams()
    # 2024/25 listed club managers under position AM. They are not players.
    players = players[players["position"].isin(POS)].copy()
    frame = _attach_context(players, market)
    for col in ("defensive_contribution", "penalties_missed", "own_goals", "expected_goals_conceded"):
        if col not in frame.columns:
            frame[col] = 0.0
    frame["price"] = frame["value"] / 10.0
    frame["element_type"] = frame["position"].map(POS)
    teams = sorted(frame["team"].unique())
    fixtures = _fixture_table(frame)

    by_gw: dict[int, tuple[TeamRatings, dict[str, pd.Series]]] = {}
    for gw in sorted(frame["GW"].unique()):
        history = frame[frame["GW"] < gw]
        rating_fx = fixtures[fixtures["GW"] < gw].copy()
        scores = history.groupby("fixture")[["team_h_score", "team_a_score"]].first()
        rating_fx = rating_fx.join(scores, on="fixture", how="inner")
        rating_fx = rating_fx.rename(columns={"home": "team_h", "away": "team_a"})
        rating_fx["finished"] = True
        rating_fx["event"] = rating_fx["GW"]
        by_gw[int(gw)] = (_ratings(rating_fx, teams), _priors(history, frame[frame["GW"] == gw], params))

    rows = []
    for element, group in frame.groupby("element", sort=False):
        group = group.sort_values(["GW", "kickoff_time"])
        recent = _State()
        season = _State()
        for gw, matches in group.groupby("GW", sort=True):
            ratings, priors = by_gw[int(gw)]
            pending = []
            for match in matches.itertuples(index=False):
                market_for, market_against, fitted_for, fitted_against = _resolved_lambdas(match, ratings)
                base_att = _clip_mult(fitted_for, ratings.avg_for(match.team), MIN_MATCHES)
                base_opp = _clip_mult(fitted_against, ratings.avg_against(match.team), MIN_MATCHES)
                usual_for = recent.lam_for / recent.matches if recent.matches else market_for
                usual_against = recent.lam_against / recent.matches if recent.matches else market_against
                new_att = _clip_mult(market_for, usual_for, recent.matches)
                new_opp = _clip_mult(market_against, usual_against, recent.matches)
                base = _score(match, season, recent, priors, params, scoring,
                              fitted_for, fitted_against, base_att, base_opp, False, False)
                new = _score(match, recent, recent, priors, params, scoring,
                             market_for, market_against, new_att, new_opp, True, True)
                rows.append({
                    "element": int(element), "GW": int(gw), "fixture": int(match.fixture),
                    "name": match.name, "position": match.position, "minutes": float(match.minutes),
                    "pred_new": new, "pred_base": base,
                    "actual": float(match.total_points), "xp": float(match.xP),
                })
                pending.append((match, market_for, market_against))
            for match, lam_for, lam_against in pending:
                recent.add_match(match, DECAY, lam_for, lam_against)
                season.add_match(match, 1.0, lam_for, lam_against)
    return pd.DataFrame(rows)
