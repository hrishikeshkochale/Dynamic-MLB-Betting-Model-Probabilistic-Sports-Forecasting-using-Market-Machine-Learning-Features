import pandas as pd
import pytest

from mlb_model import config
from mlb_model.retrosheet import classify_event, runs_on_play


@pytest.mark.parametrize("event,expected", [
    ("K", "K"), ("K+SB2", "K"), ("W", "BB"), ("W+WP.1-2", "BB"), ("IW", "IBB"), ("I", "IBB"),
    ("HP", "HBP"), ("HR/F9D+", "HR"), ("H/L7", "HR"), ("S9/L89S.2-H;1-3", "1B"),
    ("D7/L7LM.2-H;1-H", "2B"), ("DGR/L9LS", "2B"), ("T8/F8", "3B"), ("E5/G5.1-2", "ROE"),
    ("FC6/G6.1X2(64)", "FC"), ("C/E2", "CI"), ("63/G6", "OUT"), ("64(1)3/GDP/G6", "OUT"),
    ("SB2", None), ("CS2(24)", None), ("WP.3-H", None), ("PB.2-3", None), ("NP", None),
    ("BK.1-2", None), ("DI.1-2", None), ("PO1(13)", None), ("POCS2(1361)", None),
])
def test_classify_event(event, expected):
    assert classify_event(event) == expected


@pytest.mark.parametrize("event,runs", [
    ("HR/F9D+", 1),                         # solo home run: batter scores implicitly
    ("HR/F78D+.3-H;1-H", 3),                # three-run home run
    ("S9/G4.2-H;1-3", 1),
    ("PB.3-H(NR);2-3", 1),                  # runs on non-plate-appearance events count
    ("SBH", 1),                             # steal of home has no advance notation
    ("K+SBH", 1),
    ("63/G6.3XH(25)", 0),                   # thrown out at home
    ("S8.2XH(E2)", 1),                      # out overturned by an error: scores
    ("OA.1XH(E1)(72)", 0),                  # error, then a later putout: out
    ("D9/L9LS+.2-H(UR);1-H(E8)(NR)", 2),
])
def test_runs_on_play(event, runs):
    assert runs_on_play(event, classify_event(event)) == runs


GAMES = config.PROCESSED_DIR / "games.parquet"


@pytest.mark.skipif(not GAMES.exists(), reason="run the pipeline first to parse data")
def test_reconstructed_scores_match_official_game_logs():
    games = pd.read_parquet(GAMES)
    reg = games[games["game_type"] == "regular"]
    match = (reg["home_runs"] == reg["home_score"]) & (reg["away_runs"] == reg["away_score"])
    assert match.mean() > 0.995
