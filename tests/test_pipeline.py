from collections import Counter

import numpy as np
import pytest

from fplplanner.api import FPLClient
from fplplanner.chips import chip_calendar
from fplplanner.cli import main
from fplplanner.config import MAX_PER_TEAM, SQUAD_LIMITS, PlannerParams
from fplplanner.data import load_game_data
from fplplanner.optimizer import best_squad_value, optimize, plan_with_chips
from fplplanner.projections import fetch_histories, project
from fplplanner.squad import derive_free_transfers, load_manager_team, selling_price
from tests.synthetic import ENTRY_ID, NEXT_GW, generate


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    d = generate(tmp_path_factory.mktemp("fpl"))
    client = FPLClient(offline_dir=d)
    data = load_game_data(client)
    team = load_manager_team(client, data, ENTRY_ID)
    hist = fetch_histories(client, data, list(data.players.index))
    proj = project(data, histories=hist)
    return d, client, data, team, proj


def test_game_data(env):
    _, _, data, _, _ = env
    assert data.next_gw == NEXT_GW
    assert len(data.players) == 20 * 18
    assert ("wildcard", 2, 19) in data.chip_windows


def test_projections_sane(env):
    _, _, data, _, proj = env
    ev = proj.ev
    assert list(ev.columns) == data.remaining_gws
    assert ev.min().min() > -1.0
    assert ev[NEXT_GW].max() < 20
    # starters out-score bench players on average
    starters = data.players["minutes"] > 900
    assert ev.loc[starters, NEXT_GW].mean() > 2 * ev.loc[~starters, NEXT_GW].mean()
    # injured players with a future return date score 0 now
    inj = data.players[(data.players["status"] == "i")].index
    assert (ev.loc[inj, NEXT_GW] == 0).all()


def test_official_xp_replaces_the_next_gameweek(env):
    _, _, data, _, _ = env
    data.players["ep_next"] = "3.5"
    try:
        proj = project(data, histories={}, gws=[data.next_gw, data.next_gw + 1])
        assert proj.official_gw == data.next_gw
        assert (proj.ev[data.next_gw] == 3.5).all()
        assert not (proj.ev[data.next_gw + 1] == 3.5).all()
    finally:
        del data.players["ep_next"]


def test_blank_and_double(env):
    _, _, data, _, proj = env
    fx = data.fixtures
    blank_teams = set(fx[fx["event"] == 25]["team_h"]) & set(fx[fx["event"] == 25]["team_a"]) | set()
    counts = Counter(list(fx[fx["event"] == 25]["team_h"]) + list(fx[fx["event"] == 25]["team_a"]))
    dgw_team = next(t for t, n in counts.items() if n == 2)
    sgw_team = next(t for t, n in counts.items() if n == 1)
    pl = data.players
    top = lambda t: proj.ev.loc[pl.index[(pl["team"] == t) & (pl["minutes"] > 900)], 25].mean()
    assert top(dgw_team) > 1.4 * top(sgw_team) or top(dgw_team) > top(sgw_team) + 2
    gw16 = Counter(list(fx[fx["event"] == 16]["team_h"]) + list(fx[fx["event"] == 16]["team_a"]))
    blank = next(t for t in data.teams.index if t not in gw16)
    assert (proj.ev.loc[pl.index[pl["team"] == blank], 16] == 0).all()


def test_selling_price_rule():
    assert selling_price(5.0, 5.3) == 5.1
    assert selling_price(5.0, 5.1) == 5.0
    assert selling_price(5.0, 4.8) == 4.8
    assert selling_price(7.5, 8.0) == 7.7


def test_free_transfer_replay():
    hist = {"current": [{"event": g, "event_transfers": t} for g, t in
                        [(1, 0), (2, 0), (3, 0), (4, 2), (5, 0), (6, 6), (7, 0)]],
            "chips": [{"name": "wildcard", "event": 6}]}
    # GW1 free; GW2 1->2; GW3 ->3; GW4 used 2 ->2; GW5 ->3; GW6 wildcard ->4; GW7 ->5
    assert derive_free_transfers(hist, 1, 7) == 5


def _check_squad(data, ids):
    pl = data.players.loc[ids]
    assert len(ids) == 15
    assert Counter(pl["element_type"]) == Counter(SQUAD_LIMITS)
    assert pl["team"].value_counts().max() <= MAX_PER_TEAM


def test_optimizer_constraints(env):
    _, _, data, team, proj = env
    gws = data.remaining_gws[:4]
    pp = PlannerParams(horizon=4, allow_chips=False, time_limit=60)
    plan = optimize(proj.ev[gws], data.players, team.players, team.bank, team.free_transfers,
                    team.chips_available, team.selling_price, pp)
    assert plan.status == "optimal"
    prev = set(team.players)
    ft = team.free_transfers
    for g in plan.gws:
        _check_squad(data, g.squad)
        assert len(g.lineup) == 11 and set(g.lineup) <= set(g.squad)
        assert g.captain in g.lineup
        assert set(g.squad) == (prev - set(g.transfers_out)) | set(g.transfers_in)
        assert g.free_transfers == ft
        assert g.hits == max(0, len(g.transfers_in) - ft)
        assert g.bank >= -1e-6
        ft = min(5, max(ft - len(g.transfers_in), 0) + 1)
        prev = set(g.squad)
    # transfers should not make the plan worse than doing nothing
    roll = optimize(proj.ev[gws], data.players, team.players, team.bank, team.free_transfers,
                    team.chips_available, team.selling_price, pp, max_transfers=0)
    assert plan.objective >= roll.objective - 1e-6


def test_chips_and_free_hit(env):
    _, _, data, team, proj = env
    gws = data.remaining_gws[:4]
    pp = PlannerParams(horizon=4, time_limit=90)
    plan = plan_with_chips(proj.ev[gws], data.players, team.players, team.bank, team.free_transfers,
                           team.chips_available, team.selling_price, pp,
                           force_chips={gws[2]: "freehit"})
    fh = plan.gws[2]
    assert fh.chip == "freehit"
    _check_squad(data, fh.squad)
    # the real squad is unchanged across the free hit week
    assert set(plan.gws[3].squad) - set(plan.gws[3].transfers_in) <= set(plan.gws[1].squad)
    used = [g.chip for g in plan.gws if g.chip]
    assert len(used) == len(set(used))


def test_free_hit_budget(env):
    _, _, data, team, proj = env
    pool = list(data.players.index)
    pts, sq, _ = best_squad_value(proj.ev[NEXT_GW], data.players, 100.0, pool)
    _check_squad(data, sq)
    assert data.players.loc[sq, "price"].sum() <= 100.0 + 1e-6


def test_chip_calendar(env):
    _, _, data, team, proj = env
    budget = team.bank + sum(team.selling_price.values())
    cal = chip_calendar(data, proj.ev, team.players, budget, team.chips_available)
    # 3xc was used in GW8 so only the second-half TC remains
    assert "3xc@14-19" not in cal.plan and "3xc@20-38" in cal.plan
    assert all(14 <= g <= 19 for k, g in cal.plan.items() if k.endswith("@14-19"))
    gws = list(cal.plan.values())
    assert len(gws) == len(set(gws))
    assert cal.table.loc[25, "doubles"] == 4


def test_cli_end_to_end(env, capsys):
    d = env[0]
    main(["--offline", str(d), "plan", str(ENTRY_ID), "--horizon", "3", "--history-top", "20",
          "--time-limit", "60"])
    out = capsys.readouterr().out
    assert "what to do now" in out and "Season chip calendar" in out
    main(["--offline", str(d), "project", "--top", "5", "--pos", "MID", "--history-top", "0"])
    assert "MID" in capsys.readouterr().out
