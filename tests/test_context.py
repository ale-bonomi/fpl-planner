import json

from fpldevil.api import FPLClient
from fpldevil.context import TeamClient, build_context, history_ids, load_context, save_context
from fpldevil.leagues import build_leagues
from fpldevil.week import build_week
from tests.synthetic import ENTRY_ID, generate


def test_build_round_trip_serves_a_team(tmp_path):
    snap = generate(tmp_path / "api")
    client = FPLClient(cache_dir=None, offline_dir=snap)
    ctx = build_context(client)
    assert ctx.gw == ctx.data.next_gw
    assert set(ctx.timings) == {"load_game_data", "fetch_histories", "project"}
    assert set(ctx.histories) <= set(history_ids(ctx.data))

    out = save_context(ctx, client, tmp_path / "build")
    meta = json.loads((out / "public" / "meta.json").read_text())
    assert meta["gw"] == ctx.gw and meta["histories"] == len(ctx.histories)
    table = json.loads((out / "public" / "projections.json").read_text())
    assert table["gameweeks"][0] == ctx.gw
    assert len(table["players"]) == len(ctx.data.players)
    first = [p["xpts"][0] for p in table["players"]]
    assert first == sorted(first, reverse=True)

    loaded = load_context(out)
    assert loaded.gw == ctx.gw
    assert loaded.proj.ev.equals(ctx.proj.ev)

    team_client = TeamClient(out / "snapshot", cache_dir=None, offline_dir=snap)
    week = build_week(team_client, ENTRY_ID, mode="single", time_limit=10, ctx=loaded)
    assert sum(len(row) for row in week["rows"]) == 11
    assert week["gw"] == ctx.gw
    leagues = build_leagues(team_client, ENTRY_ID, [501], ctx=loaded)
    assert leagues["rival_count"] == 11
    json.dumps(week), json.dumps(leagues)


def test_team_client_reads_league_wide_data_from_the_build(tmp_path):
    snap = generate(tmp_path / "api")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "bootstrap-static.json").write_text(json.dumps({"marker": 1}))
    # Entry endpoints fall through to the normal client (offline here, live in production).
    team_client = TeamClient(tmp_path / "build", cache_dir=None, offline_dir=snap)
    assert team_client.get("bootstrap-static/") == {"marker": 1}
    assert "picks" in team_client.picks(ENTRY_ID, 13) or team_client.entry(ENTRY_ID)
