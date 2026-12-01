from datetime import datetime, timezone

import pytest

from fplplanner.concessions import (format_summary, goal_rows, parse_scoreline, record_match)


def test_parse_scoreline():
    assert parse_scoreline("Hull City 2-0 Brighton") == ("Hull City", 2, 0, "Brighton")
    assert parse_scoreline("  Brighton & Hove Albion 1 – 3 Manchester United ") == (
        "Brighton & Hove Albion", 1, 3, "Manchester United")


def test_parse_scoreline_rejects_junk():
    with pytest.raises(ValueError):
        parse_scoreline("Hull City beat Brighton")


def test_goal_rows_name_who_conceded():
    rows = goal_rows("Hull City", 2, 1, "Brighton")
    assert [r["conceded_by"] for r in rows] == ["Brighton", "Brighton", "Hull City"]
    assert rows[2]["scorer_team"] == "Brighton"


def test_record_and_replace_same_day(tmp_path):
    path = tmp_path / "concessions.json"
    when = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
    record_match(path, "Hull City 2-0 Brighton", ["left", "center"], when)
    record_match(path, "Hull City 2-0 Brighton", ["right", "right"], when)
    text = format_summary({"matches": __import__("json").loads(path.read_text())["matches"]})
    assert "Brighton: 2 conceded (right 2)" in text
    assert "left" not in text


def test_summary_orders_by_goals(tmp_path):
    path = tmp_path / "concessions.json"
    record_match(path, "Arsenal 1-0 Chelsea", ["left"])
    record_match(path, "Hull City 2-0 Brighton", ["c", "r"])
    data = __import__("json").loads(path.read_text())
    assert format_summary(data).splitlines()[0].startswith("Brighton:")
