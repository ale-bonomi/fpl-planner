"""Recent results move a team's fixture difficulty."""
import numpy as np
import pandas as pd

from fplplanner.team_strength import TeamRatings, difficulty, fixture_edge, with_form


def _flat_ratings():
    teams = [1, 2]
    level = pd.Series(0.0, index=teams)
    return TeamRatings(mu=float(np.log(1.3)), home=0.0, att=level, dfn=level.copy())


def test_a_side_that_has_been_scoring_becomes_a_harder_opponent():
    ratings = _flat_ratings()
    rows = [{"event": i + 1, "team_h": 1, "team_a": 2, "team_h_score": 3, "team_a_score": 0, "finished": True}
            for i in range(6)]
    formed = with_form(ratings, pd.DataFrame(rows))
    assert formed.avg_for(1) > ratings.avg_for(1)
    assert formed.avg_against(2) > ratings.avg_against(2)
    easy = difficulty(fixture_edge(formed, 1, 2, True))
    hard = difficulty(fixture_edge(formed, 2, 1, False))
    assert easy < hard
    assert easy <= 2
    assert hard >= 4


def test_no_results_leaves_the_rating_unchanged():
    ratings = _flat_ratings()
    formed = with_form(ratings, pd.DataFrame(columns=["event", "team_h", "team_a", "team_h_score", "team_a_score", "finished"]))
    assert formed.avg_for(1) == ratings.avg_for(1)
