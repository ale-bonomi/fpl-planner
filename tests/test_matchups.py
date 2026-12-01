import pandas as pd

from fplplanner.matchups import format_matchups, opponents_for, started_last_match


def test_only_the_previous_match_starters_are_used():
    players = pd.DataFrame({"team": [1, 1, 1], "pos": ["MID", "DEF", "MID"]}, index=[10, 11, 12])
    fixtures = pd.DataFrame([
        {"id": 1, "event": 1, "team_h": 1, "team_a": 2, "finished": True, "kickoff_time": "2026-08-01"},
        {"id": 2, "event": 2, "team_h": 2, "team_a": 1, "finished": True, "kickoff_time": "2026-08-08"},
    ])
    histories = {
        10: {"history": [{"fixture": 1, "starts": 1}, {"fixture": 2, "starts": 0}]},
        11: {"history": [{"fixture": 1, "starts": 0}, {"fixture": 2, "starts": 1}]},
        12: {"history": [{"fixture": 2, "starts": 0, "minutes": 20}]},
    }
    assert started_last_match(players, fixtures, histories, 1) == [11]


def test_a_right_winger_faces_the_left_back():
    faced = opponents_for("RW", [(4, "LB"), (5, "RB"), (6, "LWB")])
    assert [pid for pid, _ in faced] == [4, 6]


def test_blank_role_faces_defenders_as_a_forward():
    players = pd.DataFrame({
        "team": [1, 2, 2], "pos": ["FWD", "DEF", "MID"], "web_name": ["Striker", "Centre", "Mid"],
    }, index=[1, 2, 3])
    teams = pd.DataFrame({"short_name": ["AAA", "BBB"]}, index=[1, 2])
    fixtures = pd.DataFrame([
        {"id": 1, "event": 1, "team_h": 1, "team_a": 2, "finished": True, "kickoff_time": "2026-08-01"},
        {"id": 2, "event": 2, "team_h": 1, "team_a": 2, "finished": False, "kickoff_time": "2026-08-08"},
    ])
    histories = {
        1: {"history": [{"fixture": 1, "starts": 1}]},
        2: {"history": [{"fixture": 1, "starts": 1}]},
        3: {"history": [{"fixture": 1, "starts": 1}]},
    }

    class Data:
        pass
    data = Data()
    data.players = players
    data.teams = teams
    data.fixtures = fixtures
    data.name = lambda pid: players.loc[pid, "web_name"]
    roles = {"players": {
        "1": {"role": None, "fpl_pos": "FWD"},
        "2": {"role": "LCB", "fpl_pos": "DEF"},
        "3": {"role": "CM", "fpl_pos": "MID"},
    }}
    text = format_matchups(data, roles, histories, 2)
    assert "Striker FWD faces Centre LCB" in text
    assert "Striker FWD faces Centre LCB, Mid" not in text
