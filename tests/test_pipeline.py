from collections import Counter

import numpy as np
import pytest

from fplplanner.api import FPLClient
from fplplanner.chips import chip_calendar
from fplplanner.cli import main
from fplplanner.config import MAX_PER_TEAM, SQUAD_LIMITS, PlannerParams, apply_plan_mode
from fplplanner.data import load_game_data
from fplplanner.optimizer import best_squad_value, best_xi_points, optimize, plan_with_chips, squad_sell_value
from fplplanner.report import free_hit_moves, plan_report, split_free_hit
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


def test_official_xp_does_not_replace_the_model(env):
    _, _, data, _, _ = env
    data.players["ep_next"] = "3.5"
    try:
        proj = project(data, histories={}, gws=[data.next_gw, data.next_gw + 1])
        assert proj.official_gw == data.next_gw
        assert (proj.official_xp == 3.5).all()
        assert not (proj.ev[data.next_gw] == 3.5).all()
    finally:
        del data.players["ep_next"]


def test_plan_modes():
    pp = PlannerParams()
    apply_plan_mode(pp, "single", 26)
    assert (pp.horizon, pp.discount, pp.ft_value) == (1, 1.0, 0.0)
    apply_plan_mode(pp, "2", 26)
    assert (pp.horizon, pp.discount, pp.ft_value) == (2, 0.95, 1.2)
    apply_plan_mode(pp, "3", 26)
    assert pp.horizon == 3 and pp.discount == 0.95
    apply_plan_mode(pp, "4", 26)
    assert pp.horizon == 4
    apply_plan_mode(pp, "4", 2)
    assert pp.horizon == 2
    apply_plan_mode(pp, "short", 26)
    assert pp.horizon == 6 and pp.discount == 0.88
    apply_plan_mode(pp, "medium", 26)
    assert pp.horizon == 12 and pp.discount == 0.94
    apply_plan_mode(pp, "long", 26)
    assert pp.horizon == 26 and pp.discount == 0.97
    apply_plan_mode(pp, "medium", 4)
    assert pp.horizon == 4


def test_free_hit_uses_only_this_gameweek(env):
    _, _, data, team, proj = env
    gws = data.remaining_gws[:4]
    ev = proj.ev[gws].copy()
    gks = data.players.index[data.players["element_type"] == 1]
    later, now = int(gks[0]), int(gks[1])
    ev.loc[later, gws[0]] = 0.1
    ev.loc[later, gws[1:]] = 30
    ev.loc[now, gws[0]] = 30
    ev.loc[now, gws[1:]] = 0.1
    pp = PlannerParams(horizon=4, time_limit=60, mode="single")
    plan = plan_with_chips(ev, data.players, team.players, team.bank, team.free_transfers,
                           team.chips_available, team.selling_price, pp,
                           force_chips={gws[0]: "freehit"})
    fh = plan.gws[0]
    assert fh.chip == "freehit"
    assert now in fh.lineup
    assert later not in fh.lineup
    assert any("this gameweek only" in n for n in plan.notes)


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
    # GW1 free; GW2 1->2; GW3 ->3; GW4 used 2 ->2; GW5 ->3; GW6 wildcard keeps 3; GW7 ->4
    assert derive_free_transfers(hist, 1, 7) == 4
    assert derive_free_transfers(hist, 1, 7, accrue_on_chip=True) == 5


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
    text = plan_report(data, plan, proj, team.players)
    assert "Free Hit" in text and f"GW{fh.gw}" in text
    # the real squad is unchanged across the free hit week
    assert set(plan.gws[3].squad) - set(plan.gws[3].transfers_in) <= set(plan.gws[1].squad)
    used = [g.chip for g in plan.gws if g.chip]
    assert len(used) == len(set(used))


def test_free_hit_report_pairs_starters_with_starters():
    import pandas as pd
    players = pd.DataFrame({
        "element_type": [4, 4, 3, 3],
        "web_name": ["Haaland", "McBurnie", "Rogers", "Wharton"],
        "pos": ["FWD", "FWD", "MID", "MID"],
        "price": [15.7, 5.6, 8.2, 5.3],
        "team": [1, 2, 3, 4],
    }, index=[1, 2, 3, 4])

    class Data:
        pass

    class Proj:
        ev = pd.DataFrame({13: [5.5, 4.2, 7.1, 3.3]}, index=[1, 2, 3, 4])

    data = Data()
    data.players = players
    data.teams = pd.DataFrame({"short_name": ["AAA", "BBB", "CCC", "DDD"]}, index=[1, 2, 3, 4])
    data.name = lambda pid: players.loc[pid, "web_name"]
    # McBurnie would start, Wharton is only there to fill the bench.
    pairs, funding, bench = split_free_hit(data, Proj(), 13, outs=[1, 3], ins=[2, 4], lineup=[2])
    assert pairs == [(1, 2)]
    assert funding == [3]
    assert bench == [4]
    text = "\n".join(free_hit_moves(data, Proj(), 13, [1, 3], [2, 4], [2]))
    assert "Haaland" in text and "McBurnie" in text
    assert "Wharton" in text and "to fill the squad" in text
    assert "Rogers" in text and "fund the XI" in text


def test_free_hit_budget(env):
    _, _, data, team, proj = env
    pool = list(data.players.index)
    pts, sq, _ = best_squad_value(proj.ev[NEXT_GW], data.players, 100.0, pool)
    _check_squad(data, sq)
    assert data.players.loc[sq, "price"].sum() <= 100.0 + 1e-6
    assert pts == pytest.approx(best_xi_points(proj.ev[NEXT_GW], data.players, sq)[0])


def test_prefer_bonus_is_not_reported_as_points():
    import pandas as pd
    ids = [101, 102, 103, *range(201, 206), *range(301, 306), *range(401, 404)]
    pos = [1, 1, 1, *([2] * 5), *([3] * 5), *([4] * 3)]
    players = pd.DataFrame({
        "element_type": pos,
        "team": [i % 6 + 1 for i in range(len(ids))],
        "price": 5.0,
    }, index=ids)
    ev = pd.Series(0.4, index=ids)
    ev[101], ev[102], ev[103] = 2.0, 0.4, 0.4
    plain, squad, _ = best_squad_value(ev, players, 100.0, ids)
    kept, owned, _ = best_squad_value(ev, players, 100.0, ids, prefer=[102])
    assert plain == pytest.approx(kept)
    assert plain == pytest.approx(best_xi_points(ev, players, squad)[0])
    assert 102 in owned and 103 not in owned


def test_free_hit_budget_uses_the_squad_held_that_week():
    import pandas as pd
    players = pd.DataFrame({"price": [10.0, 8.0, 6.0]}, index=[1, 2, 3])
    # Started with player 1, who now sells for less than he costs.
    # A later squad that bought player 3 can only sell him for the price paid.
    original = squad_sell_value(players, [1], bank=2.0, selling_price={1: 9.0}, original={1})
    later = squad_sell_value(players, [3], bank=5.0, selling_price={1: 9.0}, original={1})
    assert original == pytest.approx(11.0)
    assert later == pytest.approx(11.0)
    rebought = squad_sell_value(players, [1], bank=0.5, selling_price={1: 9.0}, original={1})
    assert rebought == pytest.approx(9.5)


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
