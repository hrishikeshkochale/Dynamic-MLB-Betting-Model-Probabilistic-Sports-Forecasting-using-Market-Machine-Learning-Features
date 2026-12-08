import pandas as pd
import pytest

from mlb_model import config, predict

PROC = config.PROCESSED_DIR
pytestmark = pytest.mark.skipif(not (PROC / "features.parquet").exists(), reason="run the pipeline first")


def test_explain_known_game_returns_valid_probability():
    df = pd.read_parquet(PROC / "features.parquet")
    r = predict.explain(df, "PHI202510060", 109, -132)
    assert 0 < r["p_home"] < 1
    assert r["trained_through"] == 2025  # postseason game: same-season regular season is in the past
    assert r["final_score"] == "LAN 4, PHI 3"


def test_new_matchup_uses_stats_as_of_last_data_day():
    games = pd.read_parquet(PROC / "games.parquet")
    row, note = predict.matchup_features(
        games, pd.read_parquet(PROC / "pa.parquet"), pd.read_parquet(PROC / "rosters.parquet"),
        "2026-04-02", "PHI", "LAN", "luzaj001", "snelb001")
    assert row["date"] == games["date"].max() + pd.Timedelta(days=1)
    assert "regressed" in note
    assert all(pd.notna(row[config.FEATURES]))
