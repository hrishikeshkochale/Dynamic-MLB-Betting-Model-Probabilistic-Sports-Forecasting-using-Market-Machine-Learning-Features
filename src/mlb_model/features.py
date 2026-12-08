"""Pre-game feature engineering.

Rule that every function here follows: a feature for a game played on date D
may only use information from games played before D (or, for Elo and the
bullpen, games earlier in the same day's sequence). `tests/test_no_leakage.py`
checks this by changing future results and confirming no feature moves.

All model inputs are home-minus-away differences, so the model's intercept is
the home-field advantage and anything that affects both teams equally (park,
weather, league scoring level) cancels out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

PA_SLOT_WEIGHTS = np.array([4.65, 4.55, 4.43, 4.33, 4.22, 4.12, 4.02, 3.92, 3.81])
PA_SLOT_WEIGHTS = PA_SLOT_WEIGHTS / PA_SLOT_WEIGHTS.sum()  # expected PA share by lineup slot


# ---------------------------------------------------------------------------
# Generic helper: trailing-window sums for (entity, date) queries
# ---------------------------------------------------------------------------
def _cumulative_at(daily: pd.DataFrame, queries: pd.DataFrame, key: str, cols: list[str],
                   offsets: list[int]) -> list[np.ndarray]:
    """Running totals of `cols` per entity as of (query_date - offset) for each offset."""
    daily = daily.sort_values([key, "date"]).copy()
    cum = daily.groupby(key)[cols].cumsum()
    cum.columns = [f"cum_{c}" for c in cols]
    cum = pd.concat([daily[[key, "date"]], cum], axis=1)
    right = cum.rename(columns={"date": "lookup"}).sort_values("lookup")

    q = queries[[key, "date"]].copy()
    q["_row"] = np.arange(len(q))
    out = []
    for offset in offsets:
        left = q.assign(lookup=q["date"] - pd.Timedelta(days=offset))
        left = left.dropna(subset=[key]).sort_values("lookup")
        m = pd.merge_asof(left, right, on="lookup", by=key, direction="backward")
        out.append(m.set_index("_row").reindex(q["_row"])[[f"cum_{c}" for c in cols]]
                   .fillna(0.0).to_numpy())
    return out


def trailing_sum(daily: pd.DataFrame, queries: pd.DataFrame, key: str, cols: list[str],
                 window_days: int) -> pd.DataFrame:
    """Sum `cols` for each entity over [query_date - window_days, query_date - 1].

    daily:   one row per (key, date) with the stat columns
    queries: rows with columns [key, "date"]; returned frame is aligned to it
    """
    upper, lower = _cumulative_at(daily, queries, key, cols, [1, window_days + 1])
    return pd.DataFrame(upper - lower, columns=cols, index=queries.index)


def weighted_trailing_sum(daily: pd.DataFrame, queries: pd.DataFrame, key: str,
                          cols: list[str], year_weights=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Marcel-style weighted sums over the last three 365-day years.

    Year 1 is the 365 days before the game, year 2 the 365 before that, and so
    on. Returns (weighted sums, year-1 sums).
    """
    year_weights = config.PLAYER_YEAR_WEIGHTS if year_weights is None else year_weights
    n = len(year_weights)
    offsets = [1 + 365 * i for i in range(n + 1)]
    cums = _cumulative_at(daily, queries, key, cols, offsets)
    years = [cums[i] - cums[i + 1] for i in range(n)]
    weighted = sum(w * y for w, y in zip(year_weights, years))
    return (pd.DataFrame(weighted, columns=cols, index=queries.index),
            pd.DataFrame(years[0], columns=cols, index=queries.index))


def shrink(numerator, denominator, prior_rate, k):
    """Empirical-Bayes style shrinkage toward a prior rate with k pseudo-trials."""
    return (numerator + k * prior_rate) / (denominator + k)


# ---------------------------------------------------------------------------
# Elo
# ---------------------------------------------------------------------------
def elo_ratings(games: pd.DataFrame) -> pd.DataFrame:
    """Pre-game Elo for both teams, updated sequentially through every game."""
    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    home_pre, away_pre = np.empty(len(games)), np.empty(len(games))
    g = games.sort_values(["date", "game_id"])
    for i, (idx, row) in enumerate(g.iterrows()):
        for team in (row.home, row.away):
            if team not in ratings:
                ratings[team] = config.ELO_MEAN
            elif last_season[team] != row.season:
                ratings[team] += config.ELO_SEASON_REVERT * (config.ELO_MEAN - ratings[team])
            last_season[team] = row.season
        rh, ra = ratings[row.home], ratings[row.away]
        home_pre[i], away_pre[i] = rh, ra
        expected = 1 / (1 + 10 ** (-(rh + config.ELO_HFA - ra) / 400))
        delta = config.ELO_K * (row.home_win - expected)
        ratings[row.home] += delta
        ratings[row.away] -= delta
    out = pd.DataFrame({"home_elo": home_pre, "away_elo": away_pre}, index=g.index)
    return out.reindex(games.index)


# ---------------------------------------------------------------------------
# Plate-appearance level preparation
# ---------------------------------------------------------------------------
def prepare_pa(pa: pd.DataFrame) -> pd.DataFrame:
    pa = pa.copy()
    o = pa["outcome"]
    pa["BF"] = 1
    pa["K"] = (o == "K").astype(int)
    pa["BB"] = (o == "BB").astype(int)
    pa["HBP"] = (o == "HBP").astype(int)
    pa["HR"] = (o == "HR").astype(int)
    w = config.WOBA_WEIGHTS
    pa["woba_num"] = (o.map({"BB": w["BB"], "HBP": w["HBP"], "1B": w["1B"],
                             "2B": w["2B"], "3B": w["3B"], "HR": w["HR"]}).fillna(0.0))
    pa["woba_den"] = (~(o.isin(["IBB", "CI"]) | pa["sh"])).astype(int)
    pa["fip_pts"] = 13 * pa["HR"] + 3 * (pa["BB"] + pa["HBP"]) - 2 * pa["K"]
    return pa


def league_rates(pa: pd.DataFrame) -> pd.DataFrame:
    """League per-PA rates by season, used as shrinkage priors (prior season)."""
    agg = pa.groupby("season")[["BF", "K", "BB", "fip_pts", "woba_num", "woba_den"]].sum()
    rates = pd.DataFrame({
        "fip_per_bf": agg["fip_pts"] / agg["BF"],
        "kbb_per_bf": (agg["K"] - agg["BB"]) / agg["BF"],
        "woba": agg["woba_num"] / agg["woba_den"],
    })
    # Prior for season S = league rate of season S-1 (known before S starts).
    shifted = rates.shift(1)
    shifted.iloc[0] = rates.iloc[0]
    return shifted


# ---------------------------------------------------------------------------
# Feature blocks
# ---------------------------------------------------------------------------
def starting_pitcher_features(games, pa, priors, year_weights=None):
    daily = pa.groupby(["pitcher", "date"])[["BF", "K", "BB", "HBP", "HR", "fip_pts"]].sum()
    starts = (pa[pa["sp_flag"]].groupby(["pitcher", "date"])
              .agg(sp_bf=("BF", "sum"), starts=("game_id", "nunique")))
    daily = daily.join(starts, how="left").fillna(0.0).reset_index()

    out = {}
    for side in ("home", "away"):
        q = games[[f"{side}_sp", "date", "season"]].rename(columns={f"{side}_sp": "pitcher"})
        s, last_year = weighted_trailing_sum(
            daily, q, "pitcher", ["BF", "K", "BB", "HR", "fip_pts", "sp_bf", "starts"], year_weights)
        prior = priors.reindex(q["season"]).set_index(q.index)
        out[f"{side}_sp_fip"] = shrink(s["fip_pts"], s["BF"], prior["fip_per_bf"],
                                       config.SP_SHRINK_BF)
        out[f"{side}_sp_kbb"] = shrink(s["K"] - s["BB"], s["BF"], prior["kbb_per_bf"],
                                       config.SP_SHRINK_BF)
        out[f"{side}_sp_depth"] = shrink(s["sp_bf"], s["starts"], 22.0, 5)
        out[f"{side}_sp_bf_365"] = last_year["BF"]
        out[f"{side}_sp_bf_weighted"] = s["BF"]

        # Days since the pitcher's last appearance, capped (debut = cap).
        apps = daily[["pitcher", "date"]].rename(columns={"date": "last_app"}).sort_values("last_app")
        left = q.assign(lookup=q["date"] - pd.Timedelta(days=1)).reset_index()
        left = left.sort_values("lookup")
        m = pd.merge_asof(left, apps.rename(columns={"last_app": "lookup"}).assign(
            last_app=lambda d: d["lookup"]), on="lookup", by="pitcher", direction="backward")
        m = m.set_index("index").reindex(q.index)
        rest = (q["date"] - m["last_app"]).dt.days
        out[f"{side}_sp_rest"] = rest.fillna(10).clip(upper=10)
    return pd.DataFrame(out, index=games.index)


def lineup_features(games, pa, rosters, priors, year_weights=None):
    daily = (pa.groupby(["batter", "date"])[["woba_num", "woba_den"]].sum().reset_index())
    hand = rosters.set_index("player_id")
    out = {}
    lineup_woba = {}
    for side in ("home", "away"):
        lineups = np.vstack(games[f"{side}_lineup"].values)  # (n_games, 9)
        q = pd.DataFrame({"batter": lineups.ravel(),
                          "date": np.repeat(games["date"].values, 9),
                          "season": np.repeat(games["season"].values, 9)})
        s, _ = weighted_trailing_sum(daily, q, "batter", ["woba_num", "woba_den"], year_weights)
        prior = priors["woba"].reindex(q["season"]).values
        w = shrink(s["woba_num"].values, s["woba_den"].values, prior, config.BATTER_SHRINK_PA)
        lineup_woba[side] = (w.reshape(-1, 9) * PA_SLOT_WEIGHTS).sum(axis=1)

        # Platoon advantage versus the opposing starting pitcher's hand.
        opp = "away" if side == "home" else "home"
        throws = games[f"{opp}_sp"].map(hand["throws"]).fillna("R").to_numpy(dtype=object)
        bats = (pd.Series(lineups.ravel()).map(hand["bats"]).fillna("R")
                .to_numpy(dtype=object).reshape(-1, 9))
        adv = (bats == "B") | ((bats == "L") & (throws[:, None] == "R")) | \
              ((bats == "R") & (throws[:, None] == "L"))
        out[f"{side}_platoon_adv"] = adv.mean(axis=1)
        out[f"{side}_lineup_woba"] = lineup_woba[side]
    return pd.DataFrame(out, index=games.index)


def bullpen_features(games, pa, priors, n_games: int = 40):
    """Reliever quality over each team's previous `n_games` games, plus workload."""
    rel = pa[~pa["sp_flag"]]
    team_game = (rel.groupby(["fld_team", "game_id", "date"])[["BF", "fip_pts"]].sum()
                 .reset_index())
    # Every team game, even ones without a reliever, so windows count games.
    tg = pd.concat([
        games[["game_id", "date", "season"]].assign(team=games["home"]),
        games[["game_id", "date", "season"]].assign(team=games["away"]),
    ]).merge(team_game.rename(columns={"fld_team": "team"}),
             on=["team", "game_id", "date"], how="left").fillna({"BF": 0, "fip_pts": 0})
    tg = tg.sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    grp = tg.groupby("team")
    for col in ("BF", "fip_pts"):
        rolled = grp[col].transform(lambda x: x.shift(1).rolling(n_games, min_periods=1).sum())
        tg[f"pen_{col}"] = rolled.fillna(0.0)
    prior = priors["fip_per_bf"].reindex(tg["season"]).values
    tg["pen_fip"] = shrink(tg["pen_fip_pts"], tg["pen_BF"], prior, config.BULLPEN_SHRINK_BF)

    # Workload: reliever batters faced in the previous FATIGUE_DAYS days.
    daily = tg.groupby(["team", "date"])[["BF"]].sum().reset_index()
    tg["pen_fatigue"] = trailing_sum(daily, tg[["team", "date"]], "team", ["BF"],
                                     config.FATIGUE_DAYS)["BF"].values

    look = tg.set_index(["game_id", "team"])[["pen_fip", "pen_fatigue"]]
    out = {}
    for side in ("home", "away"):
        idx = pd.MultiIndex.from_arrays([games["game_id"], games[side]])
        vals = look.reindex(idx)
        out[f"{side}_bullpen_fip"] = vals["pen_fip"].values
        out[f"{side}_bullpen_fatigue"] = vals["pen_fatigue"].values
    return pd.DataFrame(out, index=games.index)


# ---------------------------------------------------------------------------
# Assemble
# ---------------------------------------------------------------------------
def build_features(games: pd.DataFrame, pa: pd.DataFrame, rosters: pd.DataFrame,
                   year_weights=None) -> pd.DataFrame:
    """All pre-game features. `year_weights` overrides config.PLAYER_YEAR_WEIGHTS."""
    games = games.sort_values(["date", "game_id"]).reset_index(drop=True)
    pa = prepare_pa(pa)
    priors = league_rates(pa)

    blocks = [
        games,
        elo_ratings(games),
        starting_pitcher_features(games, pa, priors, year_weights),
        lineup_features(games, pa, rosters, priors, year_weights),
        bullpen_features(games, pa, priors),
    ]
    df = pd.concat(blocks, axis=1)

    df["elo_diff"] = df["home_elo"] + config.ELO_HFA - df["away_elo"]
    df["elo_prob"] = 1 / (1 + 10 ** (-df["elo_diff"] / 400))
    df["lineup_woba_diff"] = df["home_lineup_woba"] - df["away_lineup_woba"]
    df["platoon_adv_diff"] = df["home_platoon_adv"] - df["away_platoon_adv"]
    # Lower FIP is better for the pitcher, so flip the sign: positive favours home.
    df["sp_fip_diff"] = df["away_sp_fip"] - df["home_sp_fip"]
    df["sp_kbb_diff"] = df["home_sp_kbb"] - df["away_sp_kbb"]
    df["sp_depth_diff"] = df["home_sp_depth"] - df["away_sp_depth"]
    df["sp_rest_diff"] = df["home_sp_rest"] - df["away_sp_rest"]
    df["bullpen_fip_diff"] = df["away_bullpen_fip"] - df["home_bullpen_fip"]
    df["bullpen_fatigue_diff"] = df["away_bullpen_fatigue"] - df["home_bullpen_fatigue"]
    return df
