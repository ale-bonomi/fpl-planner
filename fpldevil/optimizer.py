"""Multi-gameweek transfer + chip optimizer (mixed-integer program, HiGHS via SciPy).

Decision variables, per player p and gameweek t in the horizon:
  x[p,t] in squad, y[p,t] in starting XI, c[p,t] captain,
  i[p,t] / o[p,t] transferred in / out,
  tc[p,t] Triple Captain bonus and bb[p,t] Bench Boost bench (only in weeks
  where that chip can be played).
Per gameweek: free transfers available / used, hits, bank, chip binaries.
Free-transfer banking (cap 5), hits, selling prices, budget, 3-per-team,
formations, chip windows and one-chip-per-week are exact constraints.

Objective: discounted expected points (XI + captain + chip effects + a small
value for bench players, who come on as auto-subs) minus hit costs, plus a
value for free transfers still banked at the end of the horizon.

The Free Hit is evaluated as a scenario: for promising weeks the model is
re-solved with the real squad frozen, and that week's points come from the best
squad for that gameweek alone. Later weeks do not decide who is brought in.
That's exact for a one-week chip and much faster than modelling a second squad
inside the same program.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .config import (LINEUP_MAX, LINEUP_MIN, LINEUP_SIZE, MAX_FREE_TRANSFERS, MAX_PER_TEAM,
                     SQUAD_LIMITS, SQUAD_SIZE, PlannerParams)

CHIPS = ("wildcard", "freehit", "bboost", "3xc")


class _Model:
    def __init__(self):
        self.lb, self.ub, self.integ, self.obj = [], [], [], []
        self.rows, self.cols, self.vals, self.clb, self.cub = [], [], [], [], []
        self.nrow = 0

    def var(self, shape, lb=0.0, ub=1.0, integer=True):
        n = int(np.prod(shape))
        start = len(self.lb)
        self.lb += [lb] * n; self.ub += [ub] * n
        self.integ += [1 if integer else 0] * n; self.obj += [0.0] * n
        return np.arange(start, start + n).reshape(shape)

    def add(self, idx, coef, lo=-np.inf, hi=np.inf):
        idx = np.atleast_1d(np.asarray(idx)).ravel()
        coef = np.broadcast_to(np.asarray(coef, float), idx.shape).ravel()
        self.rows += [self.nrow] * len(idx); self.cols += list(idx); self.vals += list(coef)
        self.clb.append(lo); self.cub.append(hi)
        self.nrow += 1

    def fix(self, idx, value):
        for k in np.atleast_1d(idx).ravel():
            self.lb[k] = value; self.ub[k] = value

    def solve(self, time_limit, gap):
        A = coo_matrix((self.vals, (self.rows, self.cols)), shape=(self.nrow, len(self.lb))).tocsr()
        res = milp(c=-np.asarray(self.obj), integrality=np.asarray(self.integ),
                   bounds=Bounds(np.asarray(self.lb), np.asarray(self.ub)),
                   constraints=LinearConstraint(A, np.asarray(self.clb), np.asarray(self.cub)),
                   options={"time_limit": time_limit, "mip_rel_gap": gap, "disp": False})
        return res


@dataclass
class GWPlan:
    gw: int
    chip: str | None
    transfers_in: list[int]
    transfers_out: list[int]
    hits: int
    free_transfers: int          # available at the start of this GW
    bank: float                  # after this GW's transfers
    squad: list[int]
    lineup: list[int]
    bench: list[int]             # bench order (GK first, then outfield by xPts)
    captain: int
    vice: int
    xpts: float                  # expected points incl. captain/chip, minus hits


@dataclass
class Plan:
    gws: list[GWPlan]
    objective: float
    status: str
    baseline_xpts: float = 0.0   # roll the current squad, no transfers (for comparison)
    notes: list[str] = field(default_factory=list)
    mode: str = "short"


def select_pool(ev: pd.DataFrame, players: pd.DataFrame, keep: list[int], pp: PlannerParams) -> list[int]:
    total = ev.sum(axis=1)
    pool = set(keep)
    for pos, k in pp.pool_top.items():
        m = players.loc[ev.index, "element_type"] == pos
        idx = total[m].sort_values(ascending=False).index
        pool.update(idx[:k])
        value = (total[m] / players.loc[idx, "price"].reindex(total[m].index)).sort_values(ascending=False)
        pool.update(value.index[:pp.pool_value])
        cheap = players.loc[total[m].index].sort_values(["price"]).index
        cheap_ok = [c for c in cheap if total[c] > 0][:3]
        pool.update(cheap_ok)
    return sorted(int(p) for p in pool)


def optimize(ev: pd.DataFrame, players: pd.DataFrame, squad: list[int], bank: float,
             free_transfers: int, chips_available: list[tuple[str, int, int]],
             selling_price: dict[int, float] | None = None, params: PlannerParams | None = None,
             force_chips: dict[int, str] | None = None, banned: list[int] | None = None,
             locked: list[int] | None = None, allowed_chips: set[str] | None = None,
             pool: list[int] | None = None, max_transfers: int | None = None,
             free_hit_gw: int | None = None) -> Plan:
    """Optimise transfers, lineups, captaincy, Wildcard / Bench Boost / Triple Captain.

    A Free Hit is handled as a scenario (``free_hit_gw``): that week's points come
    from the best squad for that gameweek alone, while the real squad carries
    over unchanged.
    ``plan_with_chips`` tries every eligible Free Hit week and keeps the best.
    """
    pp = params or PlannerParams()
    gws = list(ev.columns)
    H = len(gws)
    force_chips = dict(force_chips or {})
    banned = set(banned or []); locked = set(locked or [])
    allowed = {"wildcard", "bboost", "3xc"} if allowed_chips is None else set(allowed_chips) - {"freehit"}
    if not pp.allow_chips:
        allowed = set()
    selling_price = selling_price or {}
    fh_t = gws.index(free_hit_gw) if free_hit_gw in gws else None

    pool = pool or select_pool(ev, players, squad + list(locked), pp)
    pool = [p for p in pool if p not in banned or p in squad]
    P = len(pool)
    E = ev.loc[pool].to_numpy(float)                       # P x H
    pos = players.loc[pool, "element_type"].to_numpy()
    team = players.loc[pool, "team"].to_numpy()
    cost = players.loc[pool, "price"].to_numpy(float)
    owned0 = np.array([1.0 if p in squad else 0.0 for p in pool])
    sell = np.array([selling_price.get(p, c) if p in squad else c for p, c in zip(pool, cost)])
    disc = pp.discount ** np.arange(H)
    benchw = np.array([pp.bench_weight[x] for x in pos])

    # which chips can be played in which week
    can = {k: np.zeros(H, bool) for k in ("wildcard", "bboost", "3xc")}
    for k in can:
        for (n, s, e) in chips_available:
            if n == k and k in allowed:
                for t, gw in enumerate(gws):
                    if s <= gw <= e and t != fh_t:
                        can[k][t] = True
    for gw, k in force_chips.items():
        if k in can and gw in gws:
            can[k][gws.index(gw)] = True

    m = _Model()
    x = m.var((P, H)); y = m.var((P, H)); c = m.var((P, H))
    xi = m.var((P, H)); xo = m.var((P, H))
    ft = m.var((H + 1,), lb=0, ub=MAX_FREE_TRANSFERS)
    fu = m.var((H,), lb=0, ub=MAX_FREE_TRANSFERS)
    hits = m.var((H,), lb=0, ub=15)
    wasted = m.var((H,), lb=0, ub=MAX_FREE_TRANSFERS, integer=False)
    money = m.var((H,), lb=0, ub=200, integer=False)
    chip = {k: m.var((H,)) for k in can}
    tc = {t: m.var((P,)) for t in range(H) if can["3xc"][t]}
    bbv = {t: m.var((P,), integer=False) for t in range(H) if can["bboost"][t]}

    for k in can:
        for t in range(H):
            if not can[k][t]:
                m.fix(chip[k][t], 0)
        for (n, s, e) in chips_available:
            if n == k:
                ts = [t for t, gw in enumerate(gws) if s <= gw <= e and can[k][t]]
                if ts:
                    m.add(chip[k][ts], 1, hi=1)
    for gw, k in force_chips.items():
        if k in chip and gw in gws:
            t = gws.index(gw)
            m.lb[chip[k][t]] = 1; m.ub[chip[k][t]] = 1
    for t in range(H):
        m.add([chip[k][t] for k in chip], 1, hi=1)

    # objective: XI + captain + bench value (as x - y) + chip extras - hits + FT value
    for t in range(H):
        if t == fh_t:
            continue  # real squad does not score on the free-hit week
        for p in range(P):
            e = E[p, t] * disc[t]
            m.obj[y[p, t]] = e * (1 - benchw[p]); m.obj[c[p, t]] = e
            m.obj[x[p, t]] = e * benchw[p]
        if t in tc:
            for p in range(P):
                m.obj[tc[t][p]] = E[p, t] * disc[t]
        if t in bbv:
            for p in range(P):
                m.obj[bbv[t][p]] = E[p, t] * disc[t] * (1 - benchw[p])
        m.obj[hits[t]] = -pp.hit_cost * disc[t]
    m.obj[ft[H]] = pp.ft_value * disc[-1]
    m.fix(ft[0], min(free_transfers, MAX_FREE_TRANSFERS))

    by_pos = {q: np.where(pos == q)[0] for q in SQUAD_LIMITS}
    by_team = {tm: np.where(team == tm)[0] for tm in np.unique(team)}

    for t in range(H):
        wc = chip["wildcard"][t]
        m.add(x[:, t], 1, SQUAD_SIZE, SQUAD_SIZE)
        for q, ids in by_pos.items():
            m.add(x[ids, t], 1, SQUAD_LIMITS[q], SQUAD_LIMITS[q])
            m.add(y[ids, t], 1, LINEUP_MIN[q], LINEUP_MAX[q])
        for ids in by_team.values():
            m.add(x[ids, t], 1, hi=MAX_PER_TEAM)
        m.add(y[:, t], 1, LINEUP_SIZE, LINEUP_SIZE)
        m.add(c[:, t], 1, 1, 1)
        if t in tc:
            m.add(np.r_[tc[t], chip["3xc"][t]], np.r_[np.ones(P), -1], hi=0)
        if t in bbv:
            m.add(np.r_[bbv[t], chip["bboost"][t]], np.r_[np.ones(P), -(SQUAD_SIZE - LINEUP_SIZE)], hi=0)
        for p in range(P):
            m.add([y[p, t], x[p, t]], [1, -1], hi=0)
            m.add([c[p, t], y[p, t]], [1, -1], hi=0)
            if t in tc:
                m.add([tc[t][p], c[p, t]], [1, -1], hi=0)
            if t in bbv:
                m.add([bbv[t][p], x[p, t], y[p, t]], [1, -1, 1], hi=0)
            if t == 0:
                m.add([x[p, t], xi[p, t], xo[p, t]], [1, -1, 1], owned0[p], owned0[p])
            else:
                m.add([x[p, t], x[p, t - 1], xi[p, t], xo[p, t]], [1, -1, -1, 1], 0, 0)
            m.add([xi[p, t], xo[p, t]], [1, 1], hi=1)
        if t == fh_t:
            m.fix(xi[:, t], 0); m.fix(xo[:, t], 0)
        if max_transfers is not None:
            m.add(xi[:, t], 1, hi=max_transfers)
        if t == 0:
            m.add(np.r_[money[t], xo[:, t], xi[:, t]], np.r_[1, -sell, cost], bank, bank)
        else:
            m.add(np.r_[money[t], money[t - 1], xo[:, t], xi[:, t]], np.r_[1, -1, -sell, cost], 0, 0)
        # free transfers and hits (a Wildcard makes the week's transfers free)
        m.add([fu[t], ft[t]], [1, -1], hi=0)
        m.add(np.r_[fu[t], xi[:, t]], np.r_[1, -np.ones(P)], hi=0)
        m.add(np.r_[hits[t], xi[:, t], fu[t], wc], np.r_[1, -np.ones(P), 1, SQUAD_SIZE], lo=0)
        if pp.max_hits_per_gw is not None:
            m.add([hits[t], wc], [1, -15], hi=pp.max_hits_per_gw)
        if pp.ft_accrue_on_chip:
            m.add([ft[t + 1], ft[t], fu[t], wasted[t]], [1, -1, 1, 1], 1, 1)
        elif t == fh_t:
            # Free Hit keeps the banked transfers and does not grant another.
            m.add([ft[t + 1], ft[t], fu[t], wasted[t]], [1, -1, 1, 1], 0, 0)
        else:
            m.add([ft[t + 1], ft[t], fu[t], wasted[t], wc], [1, -1, 1, 1, 1], 1, 1)
        if gws[t] == 1:
            m.fix(hits[t], 0)

    for p_id in banned:
        if p_id in pool:
            k = pool.index(p_id)
            m.fix(xi[k, :], 0)
    for p_id in locked:
        if p_id in pool:
            k = pool.index(p_id)
            m.fix(x[k, :], 1)

    res = m.solve(pp.time_limit, pp.mip_gap)
    if res.x is None:
        return Plan(gws=[], objective=float("nan"), status=str(res.message))
    v = np.round(res.x).astype(int)
    vf = res.x

    plans = []
    for t, gw in enumerate(gws):
        active = [k for k in chip if v[chip[k][t]] == 1]
        sq_idx = np.where(v[x[:, t]] == 1)[0]
        lu_idx = np.where(v[y[:, t]] == 1)[0]
        cap = int(np.where(v[c[:, t]] == 1)[0][0])
        bench_idx = sorted([k for k in sq_idx if k not in set(lu_idx)], key=lambda k: (pos[k] != 1, -E[k, t]))
        lu_sorted = sorted(lu_idx, key=lambda k: -E[k, t])
        vice = next(k for k in lu_sorted if k != cap)
        mult = 3 if "3xc" in active else 2
        pts = sum(E[k, t] for k in lu_idx) + (mult - 1) * E[cap, t]
        if "bboost" in active:
            pts += sum(E[k, t] for k in bench_idx)
        pts -= pp.hit_cost * v[hits[t]]
        plans.append(GWPlan(
            gw=gw, chip=active[0] if active else None,
            transfers_in=[pool[k] for k in np.where(v[xi[:, t]] == 1)[0]],
            transfers_out=[pool[k] for k in np.where(v[xo[:, t]] == 1)[0]],
            hits=int(v[hits[t]]), free_transfers=int(v[ft[t]]), bank=round(float(vf[money[t]]), 1),
            squad=[pool[k] for k in sq_idx], lineup=[pool[k] for k in lu_sorted],
            bench=[pool[k] for k in bench_idx], captain=pool[cap], vice=pool[vice], xpts=round(float(pts), 2)))
    status = "optimal" if res.status == 0 else "time limit (best found)"
    return Plan(gws=plans, objective=float(-res.fun), status=status)


def plan_with_chips(ev: pd.DataFrame, players: pd.DataFrame, squad: list[int], bank: float,
                    free_transfers: int, chips_available: list[tuple[str, int, int]],
                    selling_price: dict[int, float] | None = None, params: PlannerParams | None = None,
                    force_chips: dict[int, str] | None = None, banned=None, locked=None,
                    fh_candidates: int = 2, fh_min_gain: float = 6.0, log=None) -> Plan:
    """Solve the horizon, then try Free Hit scenarios on the most promising weeks.

    A Free Hit squad is the best squad for that gameweek alone. Players are
    ranked on that week, not on the rest of the horizon, and a tie keeps the
    player you already own.
    """
    pp = params or PlannerParams()
    selling_price = selling_price or {}
    force_chips = dict(force_chips or {})
    gws = list(ev.columns)
    forced_fh = [g for g, k in force_chips.items() if k == "freehit"]
    for g in forced_fh:
        force_chips.pop(g)
    owned = squad + list(locked or [])
    pool = select_pool(ev, players, owned, pp)
    kw = dict(selling_price=selling_price, params=pp, force_chips=force_chips, banned=banned,
              locked=locked, pool=pool)
    original = set(squad)

    def week_pool(g: int) -> list[int]:
        # The horizon pool misses a player who is only worth owning for this week.
        return sorted(set(pool) | set(select_pool(ev[[g]], players, owned, pp)))

    def held_funds(plan: Plan | None, g: int) -> tuple[list[int], float]:
        """Squad and team value going into ``g``, before that week's transfers."""
        ids, cash = list(squad), float(bank)
        if plan is not None and plan.gws and g in gws:
            t = gws.index(g)
            if t > 0:
                prev = plan.gws[t - 1]
                ids, cash = list(prev.squad), float(prev.bank)
        return ids, squad_sell_value(players, ids, cash, selling_price, original)

    fh_windows = [(s, e) for n, s, e in chips_available if n == "freehit"]
    fh_ok = [g for g in gws if any(s <= g <= e for s, e in fh_windows)] if pp.allow_chips else []
    if forced_fh:
        cands = [g for g in forced_fh if g in gws]
        base = None
    else:
        base = optimize(ev, players, squad, bank, free_transfers, chips_available, **kw)
        if log: log(f"  base plan: {base.objective:.1f} ({base.status})")
        # rank weeks by how much a one-week squad beats the planned squad's XI
        gains = []
        for g in fh_ok:
            held, tv = held_funds(base, g)
            fh_pts, _, _ = best_squad_value(ev[g], players, tv, week_pool(g), prefer=held)
            planned = next((p for p in base.gws if p.gw == g), None)
            cur = best_xi_points(ev[g], players, planned.squad)[0] if planned else 0
            gains.append((fh_pts - cur, g))
        cands = [g for gain, g in sorted(gains, reverse=True)[:fh_candidates] if gain >= fh_min_gain]
    best = base
    for g in cands:
        plan = optimize(ev, players, squad, bank, free_transfers, chips_available,
                        free_hit_gw=g, **kw)
        if not plan.gws:
            continue
        t = gws.index(g)
        prev, tv = held_funds(plan, g)
        _, fh_squad, _ = best_squad_value(ev[g], players, tv, week_pool(g), prefer=prev)
        if len(fh_squad) != SQUAD_SIZE:
            continue
        xi_pts, _, cap = best_xi_points(ev[g], players, fh_squad)
        # Points added here are the chosen squad's XI, not the solver objective.
        # The owned-player tie break must not make a free hit look more valuable.
        plan.objective += xi_pts * pp.discount ** t
        if log: log(f"  free hit GW{g}: {plan.objective:.1f}")
        if best is None or plan.objective > best.objective + 0.5:
            gp = plan.gws[t]
            lineup, bench = _xi_from_squad(ev[g], players, fh_squad)
            prev_set = set(prev)
            gp.chip = "freehit"; gp.squad = fh_squad; gp.lineup = lineup; gp.bench = bench
            gp.captain = cap; gp.vice = next(p for p in lineup if p != cap)
            gp.transfers_in = [p for p in fh_squad if p not in prev_set]
            gp.transfers_out = [p for p in prev if p not in set(fh_squad)]
            gp.xpts = round(xi_pts, 2)
            best = plan
    if best is not None:
        best.mode = pp.mode
        if any(g.chip == "freehit" for g in best.gws):
            best.notes.append("Free Hit squad maximises this gameweek only. "
                              "Points after this week do not decide who comes in.")
    return best


def _xi_core(ev_col: pd.Series, players: pd.DataFrame, squad: list[int]):
    """Best legal XI and bench order for one gameweek, plus the points and positions used.

    Plain Python over 15 players: this runs thousands of times when transfers are ranked.
    """
    squad = [int(p) for p in squad]
    pos = dict(zip(squad, players["element_type"].reindex(squad).astype(int).tolist()))
    pts = dict(zip(squad, ev_col.reindex(squad).fillna(0).astype(float).tolist()))
    by_pos = {q: sorted((p for p in squad if pos[p] == q), key=lambda p: -pts[p]) for q in (1, 2, 3, 4)}
    best, best_take = -1e9, None
    for d in range(3, 6):
        for mm in range(2, 6):
            f = 10 - d - mm
            if not 1 <= f <= 3:
                continue
            take = by_pos[1][:1] + by_pos[2][:d] + by_pos[3][:mm] + by_pos[4][:f]
            if len(take) != 11:
                continue
            total = sum(pts[p] for p in take)
            if total > best:
                best, best_take = total, take
    lineup = sorted(best_take, key=lambda p: -pts[p])
    chosen = set(lineup)
    bench = sorted([p for p in squad if p not in chosen], key=lambda p: (pos[p] != 1, -pts[p]))
    return lineup, bench, pts, pos


def _xi_from_squad(ev_col: pd.Series, players: pd.DataFrame, squad: list[int]):
    lineup, bench, _, _ = _xi_core(ev_col, players, squad)
    return lineup, bench


def squad_sell_value(players: pd.DataFrame, squad_ids, bank: float,
                     selling_price: dict[int, float], original: set[int]) -> float:
    """Bank plus what this squad would sell for.

    Players you started the horizon with sell at their selling price. Anyone
    bought since sells at the price paid. A free hit in a later week has to
    use the squad held that week, because an earlier transfer can change it.
    """
    total = float(bank)
    for p in squad_ids:
        price = float(players.loc[p, "price"])
        total += float(selling_price.get(p, price)) if p in original else price
    return total


def best_fixed_squad(ev: pd.DataFrame, players: pd.DataFrame, budget: float, pool: list[int],
                    weights: list[float] | None = None, time_limit: float = 20.0) -> tuple[float, list[int]]:
    """Best single 15 over several gameweeks, bought at current prices.

    The squad stays the same. Each week has its own XI and captain. The score
    is the weighted sum of XI plus captain, which is what ``best_xi_points``
    returns for one week. Returns ``(score, squad ids)``.
    """
    gws = list(ev.columns)
    H = len(gws)
    if H == 0 or not pool:
        return 0.0, []
    w = np.ones(H) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    E = np.column_stack([ev[g].reindex(pool).fillna(0).to_numpy(float) for g in gws])
    pos = players.loc[pool, "element_type"].to_numpy()
    team = players.loc[pool, "team"].to_numpy()
    cost = players.loc[pool, "price"].to_numpy(float)
    P = len(pool)
    m = _Model()
    x = m.var((P,))
    y = m.var((P, H))
    c = m.var((P, H))
    for t in range(H):
        for p in range(P):
            m.obj[y[p, t]] = E[p, t] * w[t]
            m.obj[c[p, t]] = E[p, t] * w[t]
            m.add([y[p, t], x[p]], [1, -1], hi=0)
            m.add([c[p, t], y[p, t]], [1, -1], hi=0)
        m.add(y[:, t], 1, LINEUP_SIZE, LINEUP_SIZE)
        m.add(c[:, t], 1, 1, 1)
        for q in SQUAD_LIMITS:
            ids = np.where(pos == q)[0]
            if len(ids):
                m.add(y[ids, t], 1, LINEUP_MIN[q], LINEUP_MAX[q])
    m.add(x, 1, SQUAD_SIZE, SQUAD_SIZE)
    for q, n in SQUAD_LIMITS.items():
        ids = np.where(pos == q)[0]
        if len(ids):
            m.add(x[ids], 1, n, n)
    for tm in np.unique(team):
        m.add(x[np.where(team == tm)[0]], 1, hi=MAX_PER_TEAM)
    m.add(x, cost, hi=budget + 1e-6)
    res = m.solve(time_limit, 0.001)
    if res.x is None:
        return 0.0, []
    v = np.round(res.x).astype(int)
    sq = [pool[k] for k in np.where(v[x] == 1)[0]]
    if len(sq) != SQUAD_SIZE:
        return 0.0, []
    return float(-res.fun), sq


def best_squad_value(ev_col: pd.Series, players: pd.DataFrame, budget: float, pool: list[int],
                     count_bench: bool = False, time_limit: float = 20.0,
                     prefer: list[int] | None = None) -> tuple[float, list[int], float]:
    """Best squad for one gameweek under a budget. Nothing after this week counts.

    ``prefer`` breaks ties toward players already owned, so a free hit does not
    swap a goalkeeper for someone with the same points this week. That bonus
    stays in the solver only. The returned points are expected points.
    Returns (xPts of XI+captain [+bench], squad ids, bench xPts)."""
    E = ev_col.reindex(pool).fillna(0).to_numpy(float)
    pos = players.loc[pool, "element_type"].to_numpy()
    team = players.loc[pool, "team"].to_numpy()
    cost = players.loc[pool, "price"].to_numpy(float)
    owned = set(prefer or [])
    P = len(pool)
    m = _Model()
    x = m.var((P,)); y = m.var((P,)); c = m.var((P,))
    for p, pid in enumerate(pool):
        keep = 0.02 if pid in owned else 0.0
        m.obj[y[p]] = E[p]
        m.obj[c[p]] = E[p]
        m.obj[x[p]] = E[p] if count_bench else keep
        if count_bench:
            m.obj[y[p]] = keep
        m.add([y[p], x[p]], [1, -1], hi=0); m.add([c[p], y[p]], [1, -1], hi=0)
    m.add(x, 1, SQUAD_SIZE, SQUAD_SIZE)
    for q in SQUAD_LIMITS:
        ids = np.where(pos == q)[0]
        m.add(x[ids], 1, SQUAD_LIMITS[q], SQUAD_LIMITS[q])
        m.add(y[ids], 1, LINEUP_MIN[q], LINEUP_MAX[q])
    for tm in np.unique(team):
        m.add(x[np.where(team == tm)[0]], 1, hi=MAX_PER_TEAM)
    m.add(y, 1, LINEUP_SIZE, LINEUP_SIZE); m.add(c, 1, 1, 1)
    m.add(x, cost, hi=budget)
    res = m.solve(time_limit, 0.001)
    if res.x is None:
        return 0.0, [], 0.0
    v = np.round(res.x).astype(int)
    sq_idx = np.where(v[x] == 1)[0]
    lu = [k for k in sq_idx if v[y[k]] == 1]
    caps = [k for k in lu if v[c[k]] == 1]
    bench = float(sum(E[k] for k in sq_idx if k not in set(lu)))
    if len(sq_idx) == SQUAD_SIZE and len(lu) == LINEUP_SIZE and len(caps) == 1:
        pts = float(sum(E[k] for k in lu) + E[caps[0]])
        if count_bench:
            pts += bench
        return pts, [pool[k] for k in sq_idx], bench
    # Fractional leftovers: drop the owned-player bonus and keep the squad.
    keep = 0.0
    for p, pid in enumerate(pool):
        if pid in owned:
            keep += 0.02 * float(res.x[y[p] if count_bench else x[p]])
    if len(sq_idx) != SQUAD_SIZE:
        return 0.0, [], 0.0
    return float(-res.fun) - keep, [pool[k] for k in sq_idx], bench


@dataclass(frozen=True)
class RankedTransfer:
    """One legal transfer, scored on the squad you already own.

    ``this_week`` and ``later`` are the change in starting XI plus captain.
    ``net`` is what the planner maximises: those points with the horizon
    discount, a little value for whoever is left on the bench, the hit, and
    the free transfer you give up.
    """
    out_id: int
    in_id: int
    rank: int
    this_week: float
    later: float
    net: float
    hits: int


def _terminal_ft(start: int, spend: int, horizon: int) -> int:
    """Free transfers left after ``horizon`` weeks, spending ``spend`` in week one."""
    ft = min(max(int(start), 0), MAX_FREE_TRANSFERS)
    for t in range(horizon):
        used = min(spend if t == 0 else 0, ft)
        ft = min(MAX_FREE_TRANSFERS, ft - used + 1)
    return ft


def _squad_objective(ev_col: pd.Series, players: pd.DataFrame, squad: list[int],
                     bench_weight: dict) -> tuple[float, float]:
    """XI plus captain, and the weighted bench, for one gameweek."""
    lineup, bench, pts, pos = _xi_core(ev_col, players, squad)
    cap = max(lineup, key=lambda pid: pts[pid])
    xi = sum(pts[p] for p in lineup) + pts[cap]
    bench_pts = sum(float(bench_weight.get(pos[p], 0.0)) * pts[p] for p in bench)
    return xi, bench_pts


def rank_transfers(ev: pd.DataFrame, players: pd.DataFrame, squad: list[int], bank: float,
                   free_transfers: int, selling_price: dict[int, float] | None = None,
                   params: PlannerParams | None = None, *, n: int = 3,
                   banned: list[int] | None = None, locked: list[int] | None = None,
                   ) -> list[RankedTransfer]:
    """The best ``n`` single transfers, best first.

    Each row is a move you could make on the current squad. The list is not a
    sequence: making the first does not assume you also make the second.
    Squad limits are exact, so the player coming in takes the same position.
    """
    pp = params or PlannerParams()
    gws = list(ev.columns)
    horizon = len(gws)
    if n <= 0 or horizon == 0 or len(squad) != SQUAD_SIZE:
        return []
    hits = 0 if free_transfers >= 1 else 1
    if hits and (pp.max_hits_per_gw is not None and pp.max_hits_per_gw < 1):
        return []
    if hits and int(gws[0]) == 1:
        return []

    selling_price = selling_price or {}
    banned_ids = {int(p) for p in (banned or [])}
    locked_ids = {int(p) for p in (locked or [])}
    owned = {int(p) for p in squad}
    pool = select_pool(ev, players, list(owned), pp)
    pool = [p for p in pool if p not in banned_ids or p in owned]

    clubs: dict[int, int] = {}
    for pid in squad:
        club = int(players.loc[pid, "team"])
        clubs[club] = clubs.get(club, 0) + 1

    disc = pp.discount ** np.arange(horizon)
    base_xi = []
    base_bench = []
    for gw in gws:
        xi, bench_pts = _squad_objective(ev[gw], players, squad, pp.bench_weight)
        base_xi.append(xi)
        base_bench.append(bench_pts)
    spend = 0 if hits else 1
    ft_cost = (_terminal_ft(free_transfers, 0, horizon) - _terminal_ft(free_transfers, spend, horizon))
    ft_cost *= pp.ft_value * float(disc[-1])
    hit_cost = pp.hit_cost * hits

    best_for_in: dict[int, tuple] = {}
    for out_id in squad:
        out_id = int(out_id)
        if out_id in locked_ids or out_id not in ev.index:
            continue
        out_pos = int(players.loc[out_id, "element_type"])
        out_club = int(players.loc[out_id, "team"])
        funds = float(bank) + float(selling_price.get(out_id, players.loc[out_id, "price"]))
        clubs[out_club] -= 1
        trial = [p for p in squad if int(p) != out_id]
        for in_id in pool:
            in_id = int(in_id)
            if in_id in owned or in_id in banned_ids or in_id not in ev.index:
                continue
            if int(players.loc[in_id, "element_type"]) != out_pos:
                continue
            if float(players.loc[in_id, "price"]) > funds + 1e-6:
                continue
            in_club = int(players.loc[in_id, "team"])
            if clubs.get(in_club, 0) >= MAX_PER_TEAM:
                continue
            new_squad = trial + [in_id]
            xi_delta = []
            bench_delta = []
            for t, gw in enumerate(gws):
                xi, bench_pts = _squad_objective(ev[gw], players, new_squad, pp.bench_weight)
                xi_delta.append(xi - base_xi[t])
                bench_delta.append(bench_pts - base_bench[t])
            this = xi_delta[0]
            later = float(sum(xi_delta[1:]))
            net = float(np.dot(xi_delta, disc) + np.dot(bench_delta, disc) - hit_cost - ft_cost)
            held = best_for_in.get(in_id)
            if held is None or net > held[0] + 1e-9 or (abs(net - held[0]) <= 1e-9 and out_id < held[1]):
                best_for_in[in_id] = (net, out_id, this, later)
        clubs[out_club] += 1

    ordered = sorted(best_for_in.items(), key=lambda item: (-item[1][0], -item[1][2], item[0]))
    ranked = []
    for rank, (in_id, (net, out_id, this, later)) in enumerate(ordered[:n], start=1):
        ranked.append(RankedTransfer(
            out_id=out_id, in_id=in_id, rank=rank, this_week=float(this), later=float(later),
            net=float(net), hits=hits))
    return ranked


def best_xi_points(ev_col: pd.Series, players: pd.DataFrame, squad: list[int]) -> tuple[float, float, int]:
    """Greedy-exact best XI from a fixed 15 (formation-valid). Returns (XI+cap, bench, captain)."""
    df = players.loc[squad, ["element_type"]].assign(ev=ev_col.reindex(squad).fillna(0).to_numpy())
    best = (-1e9, 0.0, squad[0])
    for d in range(3, 6):
        for mm in range(2, 6):
            f = 10 - d - mm
            if not 1 <= f <= 3:
                continue
            take = []
            for q, n in ((1, 1), (2, d), (3, mm), (4, f)):
                take += list(df[df["element_type"] == q]["ev"].sort_values(ascending=False).index[:n])
            if len(take) != 11:
                continue
            pts = df.loc[take, "ev"].sum()
            cap = df.loc[take, "ev"].idxmax()
            tot = pts + df.loc[cap, "ev"]
            if tot > best[0]:
                bench = df["ev"].sum() - pts
                best = (float(tot), float(bench), int(cap))
    return best
