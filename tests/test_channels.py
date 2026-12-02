import math

import pandas as pd

from fplplanner.channels import build_outlooks, match_profiles, shot_team, typical_flank, week_board
from fplplanner.team_strength import TeamRatings


def _summary():
    return {
        "from": "2026-08-21", "to": "2026-11-29",
        "teams": {"ARS": "Arsenal", "BRE": "Brentford", "CRY": "Crystal Palace", "CHE": "Chelsea"},
        "defense": {
            "ARS": {"left": 2.0, "right": 2.0},
            "BRE": {"left": 3.0, "right": 3.0},
            "CRY": {"left": 6.0, "right": 6.5},
            "CHE": {"left": 4.0, "right": 5.0},
            "AAA": {"left": 4.0, "right": 5.0},
            "BBB": {"left": 4.0, "right": 5.0},
        },
        "players": {
            "ARS": [{"player": "Bukayo Saka", "left": 0.1, "right": 1.1, "xg": 2.6}],
            "CHE": [{"player": "Morgan Rogers", "left": 1.1, "right": 0.4, "xg": 2.5},
                    {"player": "Central Striker", "left": 0.2, "right": 0.2, "xg": 3.0}],
        },
    }


def _data():
    players = pd.DataFrame([
        {"web_name": "Saka", "first_name": "Bukayo", "second_name": "Saka", "team": 1,
         "pos": "MID", "price": 10.0, "status": "a", "chance_of_playing_next_round": None},
        {"web_name": "Rogers", "first_name": "Morgan", "second_name": "Rogers", "team": 4,
         "pos": "MID", "price": 7.5, "status": "a", "chance_of_playing_next_round": None},
        {"web_name": "Striker", "first_name": "Central", "second_name": "Striker", "team": 4,
         "pos": "FWD", "price": 9.0, "status": "a", "chance_of_playing_next_round": None},
        {"web_name": "Hurt", "first_name": "Morgan", "second_name": "Rogers", "team": 4,
         "pos": "MID", "price": 7.5, "status": "i", "chance_of_playing_next_round": 0},
    ], index=[10, 30, 31, 32])
    teams = pd.DataFrame({"short_name": ["ARS", "BRE", "CRY", "CHE"]}, index=[1, 2, 3, 4])
    fixtures = pd.DataFrame([
        {"event": 14, "team_h": 1, "team_a": 2, "kickoff_time": "a", "id": 1},
        {"event": 15, "team_h": 3, "team_a": 1, "kickoff_time": "b", "id": 2},
        {"event": 16, "team_h": 1, "team_a": 3, "kickoff_time": "c", "id": 3},
        {"event": 14, "team_h": 4, "team_a": 3, "kickoff_time": "d", "id": 4},
        {"event": 15, "team_h": 3, "team_a": 4, "kickoff_time": "e", "id": 5},
        {"event": 16, "team_h": 4, "team_a": 2, "kickoff_time": "f", "id": 6},
    ])

    class Data:
        pass

    data = Data()
    data.players = players
    data.teams = teams
    data.fixtures = fixtures
    return data


def test_city_and_united_use_the_shot_map_codes():
    assert shot_team("MCI") == "MNC"
    assert shot_team("MUN") == "MAN"
    assert shot_team("ARS") == "ARS"


def test_a_right_sided_shot_meets_the_left_back():
    data = _data()
    summary = _summary()
    squad, targets, typical = build_outlooks(data, summary, [10], [14, 15, 16])
    assert squad[0].name == "Saka"
    assert squad[0].sides == {"right": 1.1}
    by_gw = {w.gw: w for w in squad[0].weeks}
    assert by_gw[15].channel == "left back"
    assert by_gw[15].opponent == "CRY"
    assert by_gw[15].home is False
    assert by_gw[15].open is True
    assert by_gw[14].open is False
    assert typical == 4.0
    assert [t.name for t in targets] == ["Rogers"]
    assert targets[0].open_weeks == 2


def test_week_board_ranks_owned_players_and_the_league():
    data = _data()
    summary = _summary()
    data.players.loc[30, "status"] = "i"
    data.players.loc[30, "chance_of_playing_next_round"] = 0
    board = week_board(data, summary, [10, 30], 15)
    attack = board["owned"]["attack"]
    assert [row["name"] for row in attack["best"]] == ["Rogers"]
    assert attack["best"][0]["score"] == 6.5
    assert attack["best"][0]["weight"] == 1.0
    assert attack["best"][0]["note"] == "Injured"
    assert [row["name"] for row in attack["worst"]] == ["Saka"]
    assert attack["worst"][0]["opponent"] == "Crystal Palace"
    assert attack["worst"][0]["channel"] == "left back"
    assert attack["worst"][0]["venue"] == "A"
    assert attack["worst"][0]["score"] == 6.0
    assert attack["worst"][0]["open"] is True
    assert [row["name"] for row in board["league"]["attack"]["best"]] == ["Saka"]
    assert board["league"]["attack"]["worst"] == []
    assert board["owned"]["defense"] == {"best": [], "worst": []}

    data.players.loc[30, "status"] = "a"
    data.players.loc[30, "chance_of_playing_next_round"] = None
    board = week_board(data, summary, [10], 15)
    attack = board["league"]["attack"]
    assert [row["name"] for row in attack["best"]] == ["Rogers"]
    assert attack["best"][0]["score"] == 6.5
    assert attack["best"][0]["yours"] is False
    assert [row["name"] for row in attack["worst"]] == ["Saka"]
    assert attack["worst"][0]["yours"] is True
    assert [row["name"] for row in board["owned"]["attack"]["best"]] == ["Saka"]
    assert board["owned"]["attack"]["worst"] == []
    assert board["typical"] == 4.0


def _ratings(att: dict, dfn: dict) -> TeamRatings:
    return TeamRatings(0.0, 0.0, pd.Series({k: math.log(v) for k, v in att.items()}),
                       pd.Series({k: math.log(v) for k, v in dfn.items()}))


def _defence_summary():
    summary = _summary()
    summary["matches"] = 10
    summary["attack"] = {
        "BRE": {"right": 20.0, "left": 5.0, "center": 5.0},
        "CRY": {"right": 2.0, "left": 5.0, "center": 8.0},
        "ARS": {"right": 5.0, "left": 5.0, "center": 5.0},
        "CHE": {"right": 5.0, "left": 5.0, "center": 5.0},
        "AAA": {"right": 5.0, "left": 5.0, "center": 5.0},
        "BBB": {"right": 5.0, "left": 5.0, "center": 5.0},
    }
    summary["defense"]["BBB"] = {"left": 6.0, "right": 6.0}
    summary["defense"]["CCC"] = {"left": 6.0, "right": 6.0}
    summary["teams"]["BBB"] = "Open Side"
    summary["teams"]["CCC"] = "Quiet Side"
    return summary


def test_a_centre_back_with_no_shots_is_on_the_board():
    data = _data()
    data.players = pd.concat([data.players, pd.DataFrame([{
        "web_name": "Stone", "first_name": "Centre", "second_name": "Stone",
        "team": 1, "pos": "DEF", "price": 4.5, "status": "a", "chance_of_playing_next_round": 100,
    }], index=[40])])
    summary = _defence_summary()
    roles = {"players": {"40": {"role": "CB", "web_name": "Stone"}}}
    board = week_board(data, summary, [40], 14, roles=roles)
    row = board["owned"]["defense"]["best"][0]
    assert row["name"] == "Stone"
    assert row["channel"] == "centre"
    assert row["opponent"] == "Brentford"
    assert row["kind"] == "defense"
    assert "shoots" not in row


def test_a_quiet_channel_and_a_high_chance_of_conceding_ranks_lower():
    data = _data()
    data.players = pd.concat([data.players, pd.DataFrame([
        {"web_name": "Wide", "first_name": "Left", "second_name": "Wide",
         "team": 1, "pos": "DEF", "price": 4.5, "status": "a", "chance_of_playing_next_round": 100},
        {"web_name": "Narrow", "first_name": "Left", "second_name": "Narrow",
         "team": 4, "pos": "DEF", "price": 4.5, "status": "a", "chance_of_playing_next_round": 100},
    ], index=[41, 42])])
    data.fixtures = pd.DataFrame([
        {"event": 14, "team_h": 1, "team_a": 2, "kickoff_time": "g", "id": 7},
        {"event": 14, "team_h": 4, "team_a": 3, "kickoff_time": "h", "id": 8},
    ])
    summary = _defence_summary()
    roles = {"players": {
        "41": {"role": "LB", "web_name": "Wide"},
        "42": {"role": "LB", "web_name": "Narrow"},
    }}
    # Team 1 faces a wide attack and is expected to concede little.
    # Team 3 faces a quiet channel and is expected to concede a lot.
    ratings = _ratings({1: 1.2, 2: 0.4, 3: 1.5, 4: 1.0},
                       {1: 1.0, 2: 1.0, 3: 1.0, 4: 2.0})
    board = week_board(data, summary, [41, 42], 14, ratings=ratings, roles=roles)
    rows = {row["name"]: row for row in board["owned"]["defense"]["best"] + board["owned"]["defense"]["worst"]}
    assert rows["Wide"]["score"] > rows["Narrow"]["score"]
    assert rows["Wide"]["sheet"] > 0
    assert rows["Narrow"]["sheet"] < 0
    assert rows["Wide"]["channel"] == "left"
    assert rows["Wide"]["faced"] > rows["Narrow"]["faced"]


def test_an_underdog_scores_less_from_the_same_channel():
    players = pd.DataFrame([
        {"web_name": "Under", "first_name": "Under", "second_name": "Dog", "team": 1,
         "pos": "MID", "price": 8.0, "status": "a", "chance_of_playing_next_round": None},
        {"web_name": "Over", "first_name": "Over", "second_name": "Dog", "team": 3,
         "pos": "MID", "price": 8.0, "status": "a", "chance_of_playing_next_round": None},
    ], index=[1, 3])
    teams = pd.DataFrame({"short_name": ["ARS", "BBB", "CHE", "CCC"]}, index=[1, 2, 3, 4])
    fixtures = pd.DataFrame([
        {"event": 14, "team_h": 1, "team_a": 2, "kickoff_time": "a", "id": 1},
        {"event": 14, "team_h": 3, "team_a": 4, "kickoff_time": "b", "id": 2},
    ])

    class Data:
        pass

    data = Data()
    data.players = players
    data.teams = teams
    data.fixtures = fixtures
    summary = _summary()
    summary["defense"]["BBB"] = {"left": 6.0, "right": 1.0}
    summary["defense"]["CCC"] = {"left": 6.0, "right": 1.0}
    summary["teams"]["BBB"] = "Open Side"
    summary["teams"]["CCC"] = "Quiet Side"
    summary["players"] = {
        "ARS": [{"player": "Under Dog", "left": 0.1, "right": 1.2, "xg": 2.0}],
        "CHE": [{"player": "Over Dog", "left": 0.1, "right": 1.2, "xg": 2.0}],
    }
    ratings = _ratings({1: 0.5, 2: 2.0, 3: 2.0, 4: 0.5}, {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    board = week_board(data, summary, [1, 3], 14, ratings=ratings)
    rows = {row["name"]: row for row in board["owned"]["attack"]["best"] + board["owned"]["attack"]["worst"]}
    assert rows["Under"]["conceded"] == rows["Over"]["conceded"] == 6.0
    assert rows["Under"]["weight"] < 1
    assert rows["Over"]["weight"] > 1
    assert rows["Under"]["score"] < 6.0 < rows["Over"]["score"]


def test_owned_and_central_players_are_not_targets():
    data = _data()
    summary = _summary()
    _, targets, _ = build_outlooks(data, summary, [30], [14, 15, 16])
    assert [t.name for t in targets] == ["Saka"]
    profiles = match_profiles(data.players, data.teams, summary)
    assert 31 in profiles
    assert profiles[31].sides(1.0) == {}
