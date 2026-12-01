"""How a plan is explained: this-week gains, free hits, and the printed XI."""
import pandas as pd

from fplplanner.optimizer import GWPlan, Plan
from fplplanner.projections import Projections
from fplplanner.report import plan_report, plan_to_dict
from fplplanner.team_strength import TeamRatings


def _players(rows):
    frame = pd.DataFrame(rows).set_index("id")
    return frame


def _data(players):
    teams = sorted(set(players["team"]))

    class Data:
        pass

    data = Data()
    data.players = players
    data.teams = pd.DataFrame({"short_name": [f"T{t}" for t in teams]}, index=teams)
    data.name = lambda pid: players.loc[pid, "web_name"]
    return data


def _proj(players, ev, xmins=None, fixtures=None):
    if xmins is None:
        xmins = pd.DataFrame(90.0, index=ev.index, columns=ev.columns)
    teams = sorted(set(players["team"]))
    text = pd.DataFrame("", index=teams, columns=ev.columns)
    if fixtures:
        for team, gw, label in fixtures:
            text.at[team, gw] = label
    level = pd.Series(0.0, index=teams)
    ratings = TeamRatings(0.0, 0.0, level, level.copy())
    return Projections(ev=ev, xmins=xmins, detail=pd.DataFrame(index=ev.index),
                       fixture_text=text, ratings=ratings)


def _gw(gw, squad, lineup, bench, captain, vice, ins, outs, xpts, hits=0, chip=None, ft=1, bank=0.0):
    return GWPlan(gw=gw, chip=chip, transfers_in=ins, transfers_out=outs, hits=hits,
                  free_transfers=ft, bank=bank, squad=squad, lineup=lineup, bench=bench,
                  captain=captain, vice=vice, xpts=xpts)


def _plan(gws, baseline=0.0):
    return Plan(gws=gws, objective=0.0, status="optimal", baseline_xpts=baseline, mode="short")


def _squad_players():
    ids = []
    rows = []
    n = 1
    for pos, code, count in (("GKP", 1, 2), ("DEF", 2, 5), ("MID", 3, 5), ("FWD", 4, 3)):
        for _ in range(count):
            ids.append(n)
            rows.append({"id": n, "web_name": f"P{n}", "element_type": code, "pos": pos,
                         "price": 5.0, "team": (n % 6) + 1})
            n += 1
    return _players(rows), ids


def test_transfer_gain_is_this_week_plus_weeks_still_holding():
    rows = [
        {"id": 1, "web_name": "Out", "element_type": 3, "pos": "MID", "price": 5.0, "team": 1},
        {"id": 2, "web_name": "In", "element_type": 3, "pos": "MID", "price": 5.0, "team": 2},
        {"id": 3, "web_name": "Keep", "element_type": 1, "pos": "GKP", "price": 4.5, "team": 3},
    ]
    players = _players(rows)
    data = _data(players)
    ev = pd.DataFrame({10: [4.0, 6.0, 2.0], 11: [4.0, 6.0, 2.0], 12: [4.0, 6.0, 2.0]}, index=[1, 2, 3])
    proj = _proj(players, ev, fixtures=[(2, 10, "ARS(H) 2")])
    held = [2, 3]
    sold = [1, 3]
    # Incoming is sold before week 3, so week 3's +2 is not part of the gain.
    gws = [
        _gw(10, held, [3, 2], [1], 3, 2, [2], [1], 10.0),
        _gw(11, held, [3, 2], [1], 3, 2, [], [], 10.0),
        _gw(12, sold, [3, 1], [2], 3, 1, [1], [2], 10.0),
    ]
    text = plan_report(data, _plan(gws), proj, sold)
    assert "+2.0 xPts this week, +2.0 later" in text
    assert "+6.0" not in text
    assert "ARS(H) 2" in text
    assert "over the horizon" not in text

    ev2 = pd.DataFrame({10: [2.0, 2.2, 1.0], 11: [4.0, 5.0, 1.0], 12: [4.0, 5.0, 1.0]}, index=[1, 2, 3])
    proj2 = _proj(players, ev2, fixtures=[(2, 10, "")])
    held_all = [
        _gw(10, held, [3, 2], [1], 3, 2, [2], [1], 10.0),
        _gw(11, held, [3, 2], [1], 3, 2, [], [], 10.0),
        _gw(12, held, [3, 2], [1], 3, 2, [], [], 10.0),
    ]
    text2 = plan_report(data, _plan(held_all), proj2, [1, 3])
    assert "+0.2 xPts this week" in text2
    assert "+2.2 xPts this week" not in text2
    assert "blank" in text2


def test_one_gameweek_plan_has_one_figure_and_a_hit_is_shown_once():
    rows = [
        {"id": 1, "web_name": "Out", "element_type": 3, "pos": "MID", "price": 5.0, "team": 1},
        {"id": 2, "web_name": "In", "element_type": 3, "pos": "MID", "price": 5.0, "team": 2},
        {"id": 3, "web_name": "Keep", "element_type": 1, "pos": "GKP", "price": 4.5, "team": 3},
    ]
    players = _players(rows)
    data = _data(players)
    ev = pd.DataFrame({10: [4.0, 6.0, 2.0]}, index=[1, 2, 3])
    proj = _proj(players, ev)
    plan = _plan([_gw(10, [2, 3], [3, 2], [1], 3, 2, [2], [1], 8.0, hits=1)])
    text = plan_report(data, plan, proj, [1, 3])
    assert "+2.0 xPts this week" in text
    assert "later" not in text
    assert text.count("−4") == 1


def test_free_hit_has_no_pair_gap_and_compares_the_kept_xi():
    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    # 1 GK, 3 DEF, 2 MID, 2 FWD so both the free-hit squad and the kept squad can field an XI.
    pos = [1, 2, 2, 2, 3, 3, 4, 4]
    names = ["Gk", "D1", "D2", "D3", "Haaland", "McBurnie", "Rogers", "Wharton"]
    rows = [{"id": i, "web_name": n, "element_type": p, "pos": "X", "price": 5.0, "team": i}
            for i, n, p in zip(ids, names, pos)]
    players = _players(rows)
    data = _data(players)
    ev = pd.DataFrame({13: [2, 2, 2, 2, 5.5, 4.2, 7.1, 3.3]}, index=ids)
    proj = _proj(players, ev)
    # Kept squad is the outs plus anyone in the free-hit squad who was not bought.
    fh_squad = [1, 2, 3, 4, 6, 8]
    lineup = [1, 2, 3, 4, 6]
    bench = [8]
    kept = [1, 2, 3, 4, 5, 7]
    gw = _gw(13, fh_squad, lineup, bench, 6, 1, [6, 8], [5, 7], xpts=20.0, chip="freehit")
    text = plan_report(data, _plan([gw], baseline=10), proj, kept)
    assert "Haaland" in text and "McBurnie" in text
    assert "->" in text
    pair_lines = [line for line in text.splitlines() if "->" in line and "OUT" in line]
    assert pair_lines
    assert all("+" not in line and "−" not in line for line in pair_lines)
    assert "more than your current XI this week" in text
    assert "Rogers -> Wharton" not in text


def test_multi_transfer_does_not_pair_a_starter_with_bench_fodder():
    rows = [
        {"id": 1, "web_name": "Haaland", "element_type": 4, "pos": "FWD", "price": 15.0, "team": 1},
        {"id": 2, "web_name": "McBurnie", "element_type": 4, "pos": "FWD", "price": 5.5, "team": 2},
        {"id": 3, "web_name": "Rogers", "element_type": 3, "pos": "MID", "price": 8.0, "team": 3},
        {"id": 4, "web_name": "Wharton", "element_type": 3, "pos": "MID", "price": 5.0, "team": 4},
        {"id": 5, "web_name": "Keeper", "element_type": 1, "pos": "GKP", "price": 4.5, "team": 5},
    ]
    players = _players(rows)
    data = _data(players)
    ev = pd.DataFrame({13: [5.5, 4.2, 7.1, 3.3, 2.0]}, index=[1, 2, 3, 4, 5])
    proj = _proj(players, ev, fixtures=[(2, 13, "blank")])
    squad = [5, 2, 4]
    lineup = [5, 2]
    bench = [4]
    gw = _gw(13, squad, lineup, bench, 2, 5, [2, 4], [1, 3], 12.0, ft=2)
    plan = _plan([gw])
    text = plan_report(data, plan, proj, [1, 3, 5])
    assert "Rogers -> Wharton" not in text
    assert "Haaland" in text and "McBurnie" in text
    payload = plan_to_dict(data, plan, proj)
    pairs = [(row["out"], row["in"]) for row in payload["gameweeks"][0]["transfers"]]
    assert ("Rogers", "Wharton") not in pairs
    assert ("Haaland", "McBurnie") in pairs
    assert payload["gameweeks"][0]["sold_to_fund"] == ["Rogers"]
    assert payload["gameweeks"][0]["bench_in"] == ["Wharton"]
    assert "xi_transfers" not in payload["gameweeks"][0]
    assert "bench_fillers" not in payload["gameweeks"][0]


def test_sheet_uses_the_plan_captain_and_marks_short_minutes():
    players, ids = _squad_players()
    # P1 and P2 are goalkeepers. Give a defender the armband and a forward more points.
    players.loc[3, "web_name"] = "Captain"
    players.loc[13, "web_name"] = "Higher"
    players.loc[4, "web_name"] = "Short"
    players.loc[5, "web_name"] = "Long"
    data = _data(players)
    ev = pd.DataFrame({10: 1.0}, index=ids)
    ev.loc[13, 10] = 9.0
    ev.loc[3, 10] = 1.5
    xmins = pd.DataFrame(90.0, index=ids, columns=[10])
    xmins.loc[4, 10] = 20
    xmins.loc[5, 10] = 85
    proj = _proj(players, ev, xmins)
    lineup = [1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15]
    bench = [2, 6, 7, 12]
    gw = _gw(10, ids, lineup, bench, captain=3, vice=1, ins=[], outs=[], xpts=12.3)
    text = plan_report(data, _plan([gw], baseline=12.3), proj, ids)
    captain_line = next(line for line in text.splitlines() if "Captain:" in line)
    assert "Captain" in captain_line.split("Vice:")[0]
    assert "Higher" not in captain_line.split("Vice:")[0]
    assert "Short ~20m" in text
    assert "Long ~" not in text
    assert "12.3" in text
    assert text.count("If they don't play") == 1


def test_later_weeks_are_provisional_and_do_not_change_this_weeks_deals():
    rows = [
        {"id": 1, "web_name": "Out", "element_type": 3, "pos": "MID", "price": 5.0, "team": 1},
        {"id": 2, "web_name": "In", "element_type": 3, "pos": "MID", "price": 5.0, "team": 2},
        {"id": 3, "web_name": "Keep", "element_type": 1, "pos": "GKP", "price": 4.5, "team": 3},
    ]
    players = _players(rows)
    data = _data(players)
    ev = pd.DataFrame({10: [4.0, 6.0, 2.0], 11: [4.0, 6.0, 2.0]}, index=[1, 2, 3])
    proj = _proj(players, ev, fixtures=[(2, 10, "CHE(a) 4")])
    gws = [
        _gw(10, [2, 3], [3, 2], [1], 3, 2, [2], [1], 40.0),
        _gw(11, [2, 3], [3, 2], [1], 3, 2, [], [], 50.0),
    ]
    plan = _plan(gws, baseline=70.0)
    text = plan_report(data, plan, proj, [1, 3])
    week2 = next(line for line in text.splitlines() if line.strip().startswith("GW11"))
    assert "provisional" in week2
    assert text.count("If they don't play") == 1
    deals = next(line for line in text.splitlines() if "while you hold them:" in line)
    gws[1].xpts = 99.0
    text2 = plan_report(data, plan, proj, [1, 3])
    deals2 = next(line for line in text2.splitlines() if "while you hold them:" in line)
    assert deals == deals2
    assert "99.0" in text2
    assert "+20.0 versus no transfers over 2 weeks, including later provisional moves." in text
    assert "+69.0 versus no transfers over 2 weeks, including later provisional moves." in text2
