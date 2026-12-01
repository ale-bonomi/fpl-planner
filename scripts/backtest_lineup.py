"""Compare the expected-points XI with the autosub XI on 2024/25 and 2025/26.

Forecasts use only earlier gameweeks of that season. Both rules share a squad.
The printed gap is actual FPL points, after official automatic substitutions.

    python scripts/backtest_lineup.py
"""
from __future__ import annotations

import multiprocessing as mp
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fplplanner.lineup import actual_points, lineup_by_autosub, lineup_by_ev, reorder_bench

CACHE = Path.home() / ".cache" / "fpl-planner" / "backtest"
SEASONS = {
    "2024/25": "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/2024-25/gws/merged_gw.csv",
    "2025/26": "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/2025-26/gws/merged_gw.csv",
}
POS = {"GKP": 1, "GK": 1, "DEF": 2, "MID": 3, "FWD": 4}
NEED = {1: 2, 2: 5, 3: 5, 4: 3}
SHRINK = 4
FIRST_GW = 8
BUDGET = 100.0
MIN_PRICE = 4.0


def load_season(name: str, url: str) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name.replace('/', '-')}.csv"
    if not path.exists() or path.stat().st_size < 1000:
        subprocess.run(["curl", "-fsSL", "-o", str(path), url], check=True)
    df = pd.read_csv(path, usecols=["element", "name", "position", "team", "minutes", "total_points", "value", "GW"])
    agg = df.groupby(["element", "GW"], as_index=False).agg(
        name=("name", "first"), position=("position", "first"), team=("team", "first"),
        minutes=("minutes", "sum"), points=("total_points", "sum"), value=("value", "first"))
    return agg


def forecasts(agg: pd.DataFrame, gw: int) -> pd.DataFrame:
    """Shrunk appearance rate and points-per-appearance from gameweeks before ``gw``."""
    team_minutes = agg.groupby(["GW", "team"])["minutes"].transform("sum")
    hist = agg[(agg["GW"] < gw) & (team_minutes > 0)].copy()
    hist["played"] = hist["minutes"] > 0
    prior_p, prior_v = {}, {}
    labels = {code: [name for name, c in POS.items() if c == code] for code in NEED}
    for code, names in labels.items():
        rows = hist[hist["position"].isin(names)]
        played = rows[rows["played"]]
        prior_p[code] = float(rows["played"].mean()) if len(rows) else 0.5
        prior_v[code] = float(played["points"].mean()) if len(played) else 2.0
    n = hist.groupby("element").size()
    a = hist.groupby("element")["played"].sum()
    s = hist[hist["played"]].groupby("element")["points"].sum()
    cur = agg[agg["GW"] == gw].drop_duplicates("element").set_index("element")
    rows = []
    for pid, r in cur.iterrows():
        code = POS.get(r["position"])
        if code is None or not r["value"]:
            continue
        nn = float(n.get(pid, 0))
        aa = float(a.get(pid, 0))
        ss = float(s.get(pid, 0.0))
        p = (aa + SHRINK * prior_p[code]) / (nn + SHRINK)
        v = (ss + SHRINK * prior_v[code]) / (aa + SHRINK)
        rows.append({"element": int(pid), "name": r["name"], "element_type": code, "team": r["team"],
                     "price": float(r["value"]) / 10.0, "ev": p * v, "p": p, "v": v,
                     "minutes": float(r["minutes"]), "points": float(r["points"])})
    return pd.DataFrame(rows).set_index("element")


def _fill_cost(pool: pd.DataFrame, rem: dict[int, int], banned: set[int], teams: Counter) -> float | None:
    cost = 0.0
    used = set(banned)
    tcount = Counter(teams)
    for code, need in rem.items():
        opts = pool[(pool["element_type"] == code) & ~pool.index.isin(used)].sort_values(["price", "ev"])
        got = 0
        for pid, r in opts.iterrows():
            if got == need:
                break
            if tcount[r["team"]] >= 3:
                continue
            cost += float(r["price"])
            tcount[r["team"]] += 1
            used.add(pid)
            got += 1
        if got < need:
            return None
    return cost


def build_squad(pool: pd.DataFrame, must: list[int] | None = None) -> list[int]:
    chosen: list[int] = []
    teams: Counter = Counter()
    rem = dict(NEED)
    budget = BUDGET
    for pid in must or []:
        r = pool.loc[pid]
        chosen.append(int(pid))
        teams[r["team"]] += 1
        rem[int(r["element_type"])] -= 1
        budget -= float(r["price"])
    banned = set(chosen)
    order = pool.sort_values(["ev", "price"], ascending=[False, True])
    for pid, r in order.iterrows():
        if pid in banned:
            continue
        code = int(r["element_type"])
        if rem[code] <= 0 or teams[r["team"]] >= 3:
            continue
        nxt = dict(rem)
        nxt[code] -= 1
        reserve = _fill_cost(pool, nxt, banned | {pid}, teams + Counter({r["team"]: 1}))
        if reserve is None or float(r["price"]) + reserve > budget + 1e-6:
            continue
        chosen.append(int(pid))
        banned.add(pid)
        teams[r["team"]] += 1
        rem[code] -= 1
        budget -= float(r["price"])
        if sum(rem.values()) == 0:
            break
    if sum(rem.values()):
        raise RuntimeError(f"could not fill a squad, short {rem}")
    return chosen


def enablers(pool: pd.DataFrame) -> list[int]:
    """Cheapest defender and midfielder who appear often enough to come on."""
    out = []
    for code in (2, 3):
        block = pool[(pool["element_type"] == code) & (pool["p"] >= 0.75)]
        if block.empty:
            block = pool[pool["element_type"] == code]
        price = block["price"].min()
        pid = block[block["price"] <= price + 1e-9].sort_values("ev", ascending=False).index[0]
        out.append(int(pid))
    return out


def _score_pack(pack):
    players, squad, ev, p, minutes, points = pack
    by_ev = lineup_by_ev(players, squad, ev, p)
    by_auto = lineup_by_autosub(players, squad, ev, p)
    by_order = reorder_bench(by_ev, players, ev, p, by_appearance=True)
    def sc(sheet, cap):
        return actual_points(sheet, minutes, points, captaincy=cap)
    return {
        "ev": sc(by_ev, True), "auto": sc(by_auto, True), "order": sc(by_order, True),
        "ev_xi": sc(by_ev, False), "auto_xi": sc(by_auto, False), "order_xi": sc(by_order, False),
        "differ": set(by_ev.lineup) != set(by_auto.lineup),
    }


def run_season(name: str, agg: pd.DataFrame) -> dict[str, pd.DataFrame]:
    jobs = []
    for kind, must in (("greedy", False), ("enabler", True)):
        for gw in range(FIRST_GW, int(agg["GW"].max()) + 1):
            pool = forecasts(agg, gw)
            if len(pool) < 15:
                continue
            squad = build_squad(pool, enablers(pool) if must else None)
            players = pool.loc[squad, ["element_type"]]
            jobs.append((name, kind, gw, (
                players, squad,
                pool.loc[squad, "ev"], pool.loc[squad, "p"],
                pool.loc[squad, "minutes"].to_dict(), pool.loc[squad, "points"].to_dict(),
            )))
    rows: dict[str, list] = {"greedy": [], "enabler": []}
    with ProcessPoolExecutor(mp_context=mp.get_context("fork")) as pool:
        fut = {pool.submit(_score_pack, job[3]): job[:3] for job in jobs}
        done = 0
        for f in as_completed(fut):
            season, kind, gw = fut[f]
            rec = f.result()
            rec["gw"] = gw
            rows[kind].append(rec)
            done += 1
            print(f"  {season} {kind} GW{gw}  {done}/{len(jobs)}", flush=True)
    return {k: pd.DataFrame(v).sort_values("gw") for k, v in rows.items()}


def summarise(frame: pd.DataFrame) -> dict:
    n = len(frame)
    differ = frame[frame["differ"]]
    def gap(col):
        return float((frame[col] - frame["ev"]).mean()) if n else float("nan")
    return {
        "gws": n,
        "ev": float(frame["ev"].mean()) if n else float("nan"),
        "auto": float(frame["auto"].mean()) if n else float("nan"),
        "order": float(frame["order"].mean()) if n else float("nan"),
        "gap": gap("auto"),
        "order_gap": gap("order"),
        "xi_gap": float((frame["auto_xi"] - frame["ev_xi"]).mean()) if n else float("nan"),
        "differ": int(frame["differ"].sum()),
        "gap_when_differ": float((differ["auto"] - differ["ev"]).mean()) if len(differ) else 0.0,
    }


def main():
    tables = []
    adopt = True
    for name, url in SEASONS.items():
        print(f"Loading {name}...", flush=True)
        agg = load_season(name, url)
        print(f"Scoring {name}...", flush=True)
        seasons = run_season(name, agg)
        for kind, frame in seasons.items():
            s = summarise(frame)
            s["season"] = name
            s["squad"] = kind
            tables.append(s)
            print(f"{name} {kind}: ev {s['ev']:.2f}  auto {s['auto']:.2f}  "
                  f"gap {s['gap']:+.3f}  order {s['order_gap']:+.3f}  "
                  f"xi-only {s['xi_gap']:+.3f}  differ {s['differ']}/{s['gws']}", flush=True)
            if kind == "greedy" and not s["gap"] > 0:
                adopt = False
    print()
    print(pd.DataFrame(tables).round(3).to_string(index=False))
    print()
    print("ADOPT" if adopt else "KEEP_EV")


if __name__ == "__main__":
    main()
