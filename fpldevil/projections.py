"""Expected FPL points per player per gameweek.

For each player we estimate
  * minutes: start probability, P(60+ | start), sub-appearance probability,
    adjusted for injury/suspension flags and parsed return dates;
  * per-90 rates for xG, xA, bonus, saves, defensive contributions and cards,
    shrunk towards a position-and-price prior so small samples don't explode;
then for every fixture we scale those rates by how many goals the player's
team is expected to score/concede in *that* fixture (team_strength), and map
everything through the FPL scoring rules. Doubles sum two fixtures, blanks
score zero.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from .config import DEF, FWD, GKP, MID, ModelParams, Scoring
from .data import GameData
from .market import TEAM_NAMES
from .team_strength import TeamRatings, difficulty, fixture_edge, fit_team_ratings

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
RETURN_RE = re.compile(r"(?:expected back|suspended until)\s+(\d{1,2})\s+([A-Za-z]{3})", re.I)

_K = np.arange(0, 41)


def _expected_floor_div(lam: np.ndarray, d: int) -> np.ndarray:
    lam = np.clip(np.asarray(lam, float), 0, None)
    pmf = poisson.pmf(_K[:, None], lam[None, :])
    return (pmf * (_K[:, None] // d)).sum(axis=0)


def _prob_at_least(lam: np.ndarray, k: int, r: float) -> np.ndarray:
    lam = np.clip(np.asarray(lam, float), 1e-9, None)
    p = r / (r + lam)
    return nbinom.sf(k - 1, r, p)


@dataclass
class Projections:
    ev: pd.DataFrame          # players x gameweeks, expected points
    xmins: pd.DataFrame       # players x gameweeks, expected minutes
    detail: pd.DataFrame      # per-player components for the first gameweek
    fixture_text: pd.DataFrame  # team x gameweek, e.g. "ARS(H), che(a)"
    ratings: TeamRatings
    official_gw: int | None = None  # gameweek FPL published an ep_next for
    official_xp: pd.Series | None = None  # that number, kept off the objective


# --------------------------------------------------------------------- rates
def _price_prior(players: pd.DataFrame, rate: pd.Series, minutes: pd.Series, p: ModelParams) -> pd.Series:
    """Per-player prior rate from a minutes-weighted linear fit on price, by position."""
    prior = pd.Series(0.0, index=players.index)
    for pos in (GKP, DEF, MID, FWD):
        m = players["element_type"] == pos
        if not m.any():
            continue
        ok = m & (minutes >= p.min_minutes_for_prior_fit)
        if ok.sum() >= 5:
            x = players.loc[ok, "price"].to_numpy()
            y = rate[ok].to_numpy()
            w = minutes[ok].to_numpy()
            A = np.vstack([np.ones_like(x), x]).T * np.sqrt(w)[:, None]
            coef, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
            pr = coef[0] + coef[1] * players.loc[m, "price"]
            # A cheap player's prior shouldn't exceed the positional 25th pct... keep it sane.
            lo = 0.0
            hi = np.quantile(y, 0.95) if len(y) else pr.max()
            prior[m] = pr.clip(lo, hi)
        else:
            tot_min = minutes[m].sum()
            prior[m] = (rate[m] * minutes[m]).sum() / tot_min if tot_min > 0 else 0.0
    return prior


def _shrunk_rate(players, total: pd.Series, k: float, p: ModelParams) -> pd.Series:
    minutes = players["minutes"].fillna(0)
    n90 = minutes / 90.0
    raw = (total / n90.replace(0, np.nan)).fillna(0)
    prior = _price_prior(players, raw, minutes, p)
    return (total.fillna(0) + prior * k) / (n90 + k)


def player_rates(players: pd.DataFrame, p: ModelParams) -> pd.DataFrame:
    r = pd.DataFrame(index=players.index)
    r["xg90"] = _shrunk_rate(players, players["expected_goals"], p.k_xg, p)
    r["xa90"] = _shrunk_rate(players, players["expected_assists"], p.k_xa, p)
    r["bonus90"] = _shrunk_rate(players, players["bonus"], p.k_bonus, p)
    r["saves90"] = _shrunk_rate(players, players["saves"], p.k_saves, p)
    r["defcon90"] = _shrunk_rate(players, players["defensive_contribution"], p.k_defcon, p)
    r["yc90"] = _shrunk_rate(players, players["yellow_cards"], p.k_cards, p)
    r["rc90"] = _shrunk_rate(players, players["red_cards"], p.k_cards * 3, p)
    r.loc[players["element_type"] != GKP, "saves90"] = 0.0
    return r


# ------------------------------------------------------------------- minutes
def _team_games(fixtures: pd.DataFrame) -> pd.Series:
    done = fixtures[fixtures["finished"]]
    return pd.concat([done["team_h"], done["team_a"]]).value_counts()


def minutes_model(data: GameData, histories: dict[int, dict] | None, p: ModelParams) -> pd.DataFrame:
    pl = data.players
    games = _team_games(data.fixtures)
    tg = pl["team"].map(games).fillna(0)
    starts = pl["starts"].fillna(0)
    minutes = pl["minutes"].fillna(0)

    # Season-total based estimates
    prior_start = (0.15 + 0.07 * (pl["price"] - 4.5)).clip(0.08, 0.8)
    p_start = (starts + prior_start * p.k_start) / (tg + p.k_start)
    mps = np.where(starts > 0, (minutes / starts.clip(lower=1)).clip(upper=90), 75.0)
    mps = pd.Series(mps, index=pl.index)
    # starters average a bit less than minutes/starts because sub minutes are included
    mps = (mps - 3).clip(30, 90)
    q60 = ((mps - 45) / 40).clip(0.3, 0.97)
    sub_m = (minutes - starts * mps).clip(lower=0)
    p_sub = ((sub_m / p.sub_minutes) / tg.clip(lower=1)).clip(0, 0.6) * (1 - p_start)
    p_sub = p_sub.where(minutes > 0, 0.02 * (1 - p_start))
    out = pd.DataFrame({"p_start": p_start, "q60": q60, "mps": mps, "p_sub": p_sub,
                        "sub_mins": p.sub_minutes})

    # Recency-weighted match-history estimates (more accurate) where available
    for pid, summ in (histories or {}).items():
        if pid not in out.index:
            continue
        hist = [h for h in summ.get("history", []) if h.get("round") is not None]
        if len(hist) < 2:
            continue
        hist = sorted(hist, key=lambda h: (h["round"], h.get("kickoff_time") or ""))
        mins = np.array([h.get("minutes", 0) for h in hist], float)
        st = np.array([h.get("starts", 1 if h.get("minutes", 0) >= 60 else 0) for h in hist], float)
        w = p.history_decay ** np.arange(len(hist))[::-1]
        ws = w.sum()
        ps = (w * st).sum() / ws
        started = st > 0
        if started.any():
            mps_h = (w[started] * mins[started]).sum() / w[started].sum()
            q60_h = (w[started] * (mins[started] >= 60)).sum() / w[started].sum()
        else:
            mps_h, q60_h = out.at[pid, "mps"], out.at[pid, "q60"]
        subs = (~started) & (mins > 0)
        psub = (w * subs).sum() / ws
        sub_mins = mins[subs].mean() if subs.any() else p.sub_minutes
        # light shrink toward the season numbers
        a = min(1.0, ws / (ws + 1.0))
        out.loc[pid, ["p_start", "mps", "q60", "p_sub", "sub_mins"]] = [
            a * ps + (1 - a) * out.at[pid, "p_start"],
            a * mps_h + (1 - a) * out.at[pid, "mps"],
            a * q60_h + (1 - a) * out.at[pid, "q60"],
            a * psub + (1 - a) * out.at[pid, "p_sub"],
            sub_mins,
        ]
    return out


def _return_date(news: str, ref: pd.Timestamp) -> pd.Timestamp | None:
    m = RETURN_RE.search(news or "")
    if not m:
        return None
    day, mon = int(m.group(1)), MONTHS.get(m.group(2).lower()[:3])
    if not mon:
        return None
    for year in (ref.year, ref.year + 1, ref.year - 1):
        try:
            d = pd.Timestamp(year=year, month=mon, day=day, tz="UTC")
        except ValueError:
            continue
        if -200 < (d - ref).days < 250:
            return d
    return None


def availability(data: GameData, gws: list[int]) -> pd.DataFrame:
    """Multiplier on playing probability per player per gameweek (0..1)."""
    pl = data.players
    av = pd.DataFrame(1.0, index=pl.index, columns=gws)
    ref = data.deadline(gws[0]) if gws else None
    ref = ref if ref is not None and not pd.isna(ref) else pd.Timestamp.now(tz="UTC")
    for pid, row in pl.iterrows():
        status = row.get("status", "a") or "a"
        chance = row.get("chance_of_playing_next_round")
        chance = None if chance is None or pd.isna(chance) else float(chance) / 100
        if status in ("u", "n"):
            av.loc[pid] = 0.0
            continue
        if status == "a" and (chance is None or chance >= 1):
            continue
        back = _return_date(row.get("news", ""), ref)
        if back is not None:
            for k, gw in enumerate(gws):
                dl = data.deadline(gw)
                if dl is None or pd.isna(dl):
                    continue
                if dl < back:
                    av.at[pid, gw] = 0.0
                elif (dl - back).days < 7:
                    av.at[pid, gw] = 0.75   # first week back: rotation / bench risk
            if chance is not None and gws:
                av.at[pid, gws[0]] = min(av.at[pid, gws[0]], chance)
            continue
        c0 = chance if chance is not None else (0.5 if status == "d" else 0.0)
        if status == "d":
            ramp = [c0, min(1.0, c0 + 0.3)]
        elif status == "s":
            ramp = [0.0]
        else:  # injured, unknown return
            unknown = "unknown" in (row.get("news", "") or "").lower()
            ramp = [c0, 0.0, 0.25, 0.5, 0.7, 0.85] if unknown else [c0, 0.4, 0.75, 0.9]
        for k, gw in enumerate(gws[:len(ramp)]):
            av.at[pid, gw] = ramp[k]
    return av


# --------------------------------------------------------------- projection
def _fixture_text(data: GameData, gws: list[int], ratings: TeamRatings) -> pd.DataFrame:
    short = data.teams["short_name"] if "short_name" in data.teams else data.teams.index.astype(str)
    ft = pd.DataFrame("", index=data.teams.index, columns=gws)
    fx = data.fixtures[data.fixtures["event"].isin(gws)]
    for _, f in fx.sort_values("kickoff_time" if "kickoff_time" in fx else "id").iterrows():
        g = int(f["event"])
        for team, opp, tag in ((f["team_h"], f["team_a"], "H"), (f["team_a"], f["team_h"], "a")):
            mark = difficulty(fixture_edge(ratings, int(team), int(opp), tag == "H"))
            s = f"{short[opp]}({tag}) {mark}"
            ft.at[team, g] = s if not ft.at[team, g] else ft.at[team, g] + ", " + s
    return ft


def _market_goals(teams: pd.DataFrame, market: pd.DataFrame | None) -> dict[tuple[int, int], tuple[float, float]]:
    """Closing-line expected goals keyed by (home id, away id).

    Missing teams are left unmatched. The caller then keeps the fitted lambda.
    """
    if market is None or len(market) == 0 or "lam_home" not in market.columns:
        return {}
    names: dict[str, int] = {}
    for tid, row in teams.iterrows():
        for col in ("name", "short_name"):
            if col not in teams.columns or pd.isna(row[col]):
                continue
            raw = str(row[col])
            names[raw] = int(tid)
            names[TEAM_NAMES.get(raw, raw)] = int(tid)
    out = {}
    for match in market.itertuples(index=False):
        home, away = names.get(str(match.home)), names.get(str(match.away))
        if home is None or away is None:
            continue
        out[(home, away)] = (float(match.lam_home), float(match.lam_away))
    return out


def project(data: GameData, gws: list[int] | None = None, histories: dict | None = None,
            scoring: Scoring | None = None, params: ModelParams | None = None,
            market: pd.DataFrame | None = None) -> Projections:
    scoring = scoring or Scoring()
    p = params or ModelParams()
    gws = gws or data.remaining_gws
    pl = data.players
    ratings = fit_team_ratings(pl, data.teams, data.fixtures, p, histories=histories)
    market_goals = _market_goals(data.teams, market)
    rates = player_rates(pl, p)
    mm = minutes_model(data, histories, p)
    av = availability(data, gws)

    pos = pl["element_type"].to_numpy()
    team = pl["team"].to_numpy()
    goal_pts = np.vectorize(scoring.goal.get)(pos)
    cs_pts = np.vectorize(scoring.clean_sheet.get)(pos)
    gc_pts = np.vectorize(scoring.goals_conceded_per_2.get)(pos)
    dthr = np.array([scoring.defcon_threshold.get(x) or 0 for x in pos])

    avg_for = np.array([ratings.avg_for(t) for t in team])
    avg_against = np.array([ratings.avg_against(t) for t in team])

    ev = pd.DataFrame(0.0, index=pl.index, columns=gws)
    xm = pd.DataFrame(0.0, index=pl.index, columns=gws)
    detail = None

    fx = data.fixtures[data.fixtures["event"].isin(gws)]
    for gw in gws:
        gfx = fx[fx["event"] == gw]
        # team -> list of (fitted for, fitted against, against used for CS / conceded / saves)
        per_team: dict[int, list[tuple[float, float, float]]] = {}
        for _, f in gfx.iterrows():
            home_id, away_id = int(f["team_h"]), int(f["team_a"])
            lh, la = ratings.expected_goals(home_id, away_id)
            quoted = market_goals.get((home_id, away_id))
            # Closing odds move clean sheets, goals conceded and saves only.
            # Chance creation stays on the xG-fit lambda.
            home_against = quoted[1] if quoted else la
            away_against = quoted[0] if quoted else lh
            per_team.setdefault(home_id, []).append((lh, la, home_against))
            per_team.setdefault(away_id, []).append((la, lh, away_against))
        max_n = max((len(v) for v in per_team.values()), default=0)
        tot = np.zeros(len(pl)); tot_min = np.zeros(len(pl))
        comp = {k: np.zeros(len(pl)) for k in ("xg", "xa", "cs", "app", "defcon", "bonus", "saves")}
        a = av[gw].to_numpy()
        for k in range(max_n):
            lam_for = np.array([per_team[t][k][0] if t in per_team and len(per_team[t]) > k else np.nan for t in team])
            lam_def = np.array([per_team[t][k][2] if t in per_team and len(per_team[t]) > k else np.nan for t in team])
            plays = ~np.isnan(lam_for)
            lam_for = np.nan_to_num(lam_for); lam_def = np.nan_to_num(lam_def)
            rot = 1.0 if k == 0 else p.dgw_rotation
            ps = mm["p_start"].to_numpy() * a * rot * plays
            psub = mm["p_sub"].to_numpy() * a * plays
            mps = mm["mps"].to_numpy()
            q60 = mm["q60"].to_numpy()
            p60 = ps * q60
            p_any = np.clip(ps + psub, 0, 1)
            emins = ps * mps + psub * mm["sub_mins"].to_numpy()
            frac = emins / 90.0
            att_mult = np.where(avg_for > 0, lam_for / avg_for, 1.0)
            opp_mult = np.where(avg_against > 0, lam_def / avg_against, 1.0)

            xg = rates["xg90"].to_numpy() * frac * att_mult
            xa = rates["xa90"].to_numpy() * frac * att_mult
            app = p60 * scoring.appearance_60 + (p_any - p60) * scoring.appearance_lt60
            on_frac = np.clip(mps / 90.0, 0, 1)
            cs = p60 * np.exp(-lam_def * on_frac) * cs_pts
            gc = ps * _expected_floor_div(lam_def * on_frac, 2) * gc_pts
            sv = ps * _expected_floor_div(rates["saves90"].to_numpy() * on_frac * opp_mult, 3) * scoring.saves_per_3
            dc_lam = rates["defcon90"].to_numpy() * on_frac
            dc = np.where(dthr > 0, ps * _prob_at_least(dc_lam, np.maximum(dthr, 1), p.defcon_dispersion), 0) * scoring.defcon_points
            bonus = rates["bonus90"].to_numpy() * frac * ((1 - p.bonus_attack_share) + p.bonus_attack_share * att_mult)
            cards = frac * (rates["yc90"].to_numpy() * scoring.yellow + rates["rc90"].to_numpy() * scoring.red)

            pts = app + xg * goal_pts + xa * scoring.assist + cs + gc + sv + dc + bonus + cards
            tot += pts
            tot_min += emins
            comp["xg"] += xg; comp["xa"] += xa; comp["cs"] += cs; comp["app"] += app
            comp["defcon"] += dc; comp["bonus"] += bonus; comp["saves"] += sv
        ev[gw] = tot
        xm[gw] = tot_min
        if detail is None:
            detail = pd.DataFrame({
                "name": pl["web_name"], "team": pl["team"], "pos": pl["pos"], "price": pl["price"],
                "xmins": tot_min, "xG": comp["xg"], "xA": comp["xa"], "cs_pts": comp["cs"],
                "defcon_pts": comp["defcon"], "bonus": comp["bonus"], "saves_pts": comp["saves"],
                "xpts": tot, "p_start": mm["p_start"] * av[gw], "status": pl["status"],
            }, index=pl.index)

    if detail is None:
        detail = pd.DataFrame(index=pl.index)
    ev = ev.round(3)
    official_gw, official_xp = _official_xp(pl, data.next_gw)
    return Projections(ev=ev, xmins=xm.round(1), detail=detail,
                       fixture_text=_fixture_text(data, gws, ratings), ratings=ratings,
                       official_gw=official_gw, official_xp=official_xp)


def _official_xp(players: pd.DataFrame, next_gw: int) -> tuple[int | None, pd.Series | None]:
    """FPL's published ``ep_next``, recorded and then left unused.

    It is almost the same number as ``ep_this`` and does not follow the fixture,
    so a one-week squad built from it chases the wrong players. Every gameweek,
    including a Free Hit, is scored with this model instead.
    """
    if "ep_next" not in players.columns:
        return None, None
    xp = pd.to_numeric(players["ep_next"], errors="coerce")
    if int(xp.notna().sum()) < 20:
        return None, None
    return next_gw, xp


def fetch_histories(client, data: GameData, ids) -> dict[int, dict]:
    out = {}
    for pid in ids:
        try:
            out[int(pid)] = client.element_summary(int(pid))
        except Exception:  # noqa: BLE001
            continue
    return out


def quick_candidates(data: GameData, n: int) -> list[int]:
    """Cheap pre-ranking used to decide whose match histories to download."""
    pl = data.players
    score = (pl["expected_goals"].fillna(0) * 5 + pl["expected_assists"].fillna(0) * 3
             + pl["total_points"].fillna(0) * 0.5 + pl["minutes"].fillna(0) / 90)
    return list(score.sort_values(ascending=False).index[:n])
