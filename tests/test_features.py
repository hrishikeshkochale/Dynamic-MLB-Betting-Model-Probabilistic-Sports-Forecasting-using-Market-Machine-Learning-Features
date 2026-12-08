import numpy as np
import pandas as pd
import pytest

from mlb_model import config, features as F


def test_trailing_sum_excludes_game_day_and_respects_window():
    daily = pd.DataFrame({
        "pid": ["a", "a", "a", "b"],
        "date": pd.to_datetime(["2020-01-01", "2020-01-05", "2020-01-10", "2020-01-05"]),
        "x": [1.0, 10.0, 100.0, 7.0],
    })
    q = pd.DataFrame({"pid": ["a", "a", "a", "b", "c"],
                      "date": pd.to_datetime(["2020-01-05", "2020-01-10", "2020-01-12",
                                              "2020-01-06", "2020-01-06"])})
    out = F.trailing_sum(daily, q, "pid", ["x"], window_days=6)
    # 01-05: only 01-01 is before the day and within 6 days -> 1
    # 01-10: 01-05 within [01-04, 01-09] -> 10 (01-01 is outside, 01-10 is the game day)
    # 01-12: [01-06, 01-11] -> 100
    # b on 01-06 -> 7; unknown player c -> 0
    np.testing.assert_allclose(out["x"].to_numpy(), [1.0, 10.0, 100.0, 7.0, 0.0])


def test_shrink_moves_small_samples_toward_prior():
    assert F.shrink(0, 0, 0.3, 100) == pytest.approx(0.3)
    small = F.shrink(10, 20, 0.3, 100)     # 0.50 observed on 20 trials
    large = F.shrink(500, 1000, 0.3, 100)  # 0.50 observed on 1000 trials
    assert 0.3 < small < large < 0.5


PROC = config.PROCESSED_DIR


@pytest.mark.skipif(not (PROC / "pa.parquet").exists(), reason="run the pipeline first")
def test_no_future_information_leaks_into_features():
    """Scramble every result after a cutoff date; features up to the cutoff must not move."""
    games = pd.read_parquet(PROC / "games.parquet")
    pa = pd.read_parquet(PROC / "pa.parquet")
    rosters = pd.read_parquet(PROC / "rosters.parquet")
    games = games[games["season"].isin([2018, 2019])].reset_index(drop=True)
    pa = pa[pa["season"].isin([2018, 2019])].reset_index(drop=True)
    cutoff = pd.Timestamp("2019-07-01")

    base = F.build_features(games, pa, rosters).set_index("game_id")

    g2, p2 = games.copy(), pa.copy()
    future_g, future_p = g2["date"] > cutoff, p2["date"] > cutoff
    g2.loc[future_g, "home_win"] = 1 - g2.loc[future_g, "home_win"]
    p2.loc[future_p, "outcome"] = "HR"
    p2.loc[future_p, "sp_flag"] = ~p2.loc[future_p, "sp_flag"]
    changed = F.build_features(g2, p2, rosters).set_index("game_id")

    past = base.index[base["date"] <= cutoff]
    cols = config.FEATURES
    pd.testing.assert_frame_equal(base.loc[past, cols], changed.loc[past, cols])
    # Sanity check that the scramble did change later features.
    later = base.index[base["date"] > cutoff + pd.Timedelta(days=7)]
    assert not np.allclose(base.loc[later, "sp_fip_diff"], changed.loc[later, "sp_fip_diff"])


def test_weighted_trailing_sum_applies_year_weights():
    daily = pd.DataFrame({
        "pid": ["a", "a", "a"],
        "date": pd.to_datetime(["2024-06-01", "2023-06-01", "2022-06-01"]),
        "x": [1.0, 1.0, 1.0],
    })
    q = pd.DataFrame({"pid": ["a"], "date": pd.to_datetime(["2025-03-01"])})
    weighted, last_year = F.weighted_trailing_sum(daily, q, "pid", ["x"], (1.0, 0.8, 0.6))
    # 2024-06 is in year 1, 2023-06 in year 2, 2022-06 in year 3 counting back from 2025-03-01
    assert weighted["x"].iloc[0] == pytest.approx(1.0 + 0.8 + 0.6)
    assert last_year["x"].iloc[0] == pytest.approx(1.0)


@pytest.mark.skipif(not (PROC / "features.parquet").exists(), reason="run the pipeline first")
def test_recent_odds_cover_most_games_with_sane_margins():
    from mlb_model.odds_math import implied_prob
    df = pd.read_parquet(PROC / "features.parquet")
    recent = df[(df["season"] >= 2022) & (df["game_type"] == "regular")]
    assert recent["home_close_ml"].notna().mean() > 0.95
    over = implied_prob(recent["home_close_ml"].dropna()) + implied_prob(recent["away_close_ml"].dropna())
    assert 1.02 < np.median(over) < 1.06
