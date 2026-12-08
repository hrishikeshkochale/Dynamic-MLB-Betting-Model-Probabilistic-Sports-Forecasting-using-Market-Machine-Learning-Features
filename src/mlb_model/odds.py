"""Load historical moneylines and attach them to Retrosheet games.

Data-quality note
-----------------
In the scraped SportsBookReview archive the two teams in a record are not
always from the same game: the source spreadsheets list the visitor and home
team on consecutive rows, and the scraper's pairing drifts by one row in
places. Taking records at face value gives "games" between teams that never
met, with implied probabilities summing to anything from 0.54 to 1.54.

The fix used here does not trust the pairing at all. Every record is split
into two team-rows (team, date, runs scored, moneylines). Each team-row is
then matched to the Retrosheet team-game with the same date, team and runs
scored. Only games where both teams match exactly once, and where the two
closing lines imply a realistic bookmaker margin, are kept.

2022-2025 lines come from ESPN's odds API: one row per game and sportsbook.
They are matched to Retrosheet by date and teams (doubleheaders by start
time), and the market price is the median across books.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .odds_math import american_to_decimal, decimal_to_american, implied_prob

SBR_TO_RETRO = {
    "Angels": "ANA", "Astros": "HOU", "Athletics": "OAK", "Blue Jays": "TOR",
    "Braves": "ATL", "Brewers": "MIL", "Cardinals": "SLN", "CUB": "CHN",
    "Cubs": "CHN", "Diamondbacks": "ARI", "Dodgers": "LAN", "LOS": "LAN",
    "Indians": "CLE", "KAN": "KCA", "Mariners": "SEA", "Marlins": "MIA",
    "Mets": "NYN", "Nationals": "WAS", "Orioles": "BAL", "Phillies": "PHI",
    "Pirates": "PIT", "Rangers": "TEX", "Reds": "CIN", "Red Sox": "BOS",
    "Rockies": "COL", "SDG": "SDN", "SFG": "SFN", "SFO": "SFN", "TAM": "TBA",
    "Tigers": "DET", "Twins": "MIN", "White Sox": "CHA", "Yankees": "NYA",
}

MIN_OVERROUND, MAX_OVERROUND = 1.0, 1.10


def load_team_rows() -> pd.DataFrame:
    raw = pd.DataFrame(json.load(open(config.ODDS_DIR / "mlb_archive_10Y.json")))
    raw["date"] = pd.to_datetime(raw["date"].astype("Int64").astype(str), format="%Y%m%d",
                                 errors="coerce")
    sides = []
    for side in ("home", "away"):
        part = pd.DataFrame({
            "date": raw["date"],
            "team": raw[f"{side}_team"].map(SBR_TO_RETRO),
            "runs": pd.to_numeric(raw[f"{side}_final"], errors="coerce"),
            "open_ml": pd.to_numeric(raw[f"{side}_open_ml"], errors="coerce"),
            "close_ml": pd.to_numeric(raw[f"{side}_close_ml"], errors="coerce"),
        })
        sides.append(part)
    rows = pd.concat(sides, ignore_index=True).dropna(subset=["date", "team", "runs", "close_ml"])
    # Marlins were "FLO" in Retrosheet before the 2012 rename.
    rows.loc[(rows["team"] == "MIA") & (rows["date"].dt.year < 2012), "team"] = "FLO"
    rows["runs"] = rows["runs"].astype(int)
    # The same team-row can appear twice when the source pairing duplicated it.
    return rows.drop_duplicates(subset=["date", "team", "runs", "close_ml"])


def sbr_odds(games: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """2011-2021: re-pair the SportsBookReview archive by date, team and runs."""
    team_rows = load_team_rows()
    g = games[games["season"].isin(config.SBR_ODDS_SEASONS)]
    retro_rows = pd.concat([
        g[["game_id", "date"]].assign(team=g["home"], runs=g["home_score"], side="home"),
        g[["game_id", "date"]].assign(team=g["away"], runs=g["away_score"], side="away"),
    ], ignore_index=True)

    merged = retro_rows.merge(team_rows, on=["date", "team", "runs"], how="inner")
    # Doubleheaders with identical scores are ambiguous: drop rather than guess.
    merged = merged[~merged.duplicated(["game_id", "side"], keep=False)]
    merged = merged[~merged.duplicated(["date", "team", "runs", "close_ml"], keep=False)]

    wide = merged.pivot(index="game_id", columns="side", values=["open_ml", "close_ml"])
    wide.columns = [f"{side}_{col}" for col, side in wide.columns]
    wide = wide.dropna(subset=["home_close_ml", "away_close_ml"]).reset_index()
    return _validate(wide, len(g), "SportsBookReview archive")


# ---------------------------------------------------------------------------
# 2022-2025: ESPN odds API rows (one per game and sportsbook)
# ---------------------------------------------------------------------------
ESPN_TO_RETRO = {
    "ARI": "ARI", "ATL": "ATL", "BAL": "BAL", "BOS": "BOS", "CHC": "CHN", "CHW": "CHA",
    "CIN": "CIN", "CLE": "CLE", "COL": "COL", "DET": "DET", "HOU": "HOU", "KC": "KCA",
    "LAA": "ANA", "LAD": "LAN", "MIA": "MIA", "MIL": "MIL", "MIN": "MIN", "NYM": "NYN",
    "NYY": "NYA", "OAK": "OAK", "ATH": "ATH", "PHI": "PHI", "PIT": "PIT", "SD": "SDN",
    "SEA": "SEA", "SF": "SFN", "STL": "SLN", "TB": "TBA", "TEX": "TEX", "TOR": "TOR",
    "WSH": "WAS",
}


def _consensus(rows: pd.DataFrame, home_col: str, away_col: str) -> pd.DataFrame:
    """Median price per side across books that quote a sane two-way line."""
    r = rows.dropna(subset=[home_col, away_col])
    over = implied_prob(r[home_col]) + implied_prob(r[away_col])
    r = r[(over >= MIN_OVERROUND) & (over <= MAX_OVERROUND)]
    agg = r.assign(hd=american_to_decimal(r[home_col]), ad=american_to_decimal(r[away_col])) \
        .groupby("event_id").agg(hd=("hd", "median"), ad=("ad", "median"), books=("hd", "size"))
    return pd.DataFrame({"home": decimal_to_american(agg["hd"]),
                         "away": decimal_to_american(agg["ad"]),
                         "books": agg["books"]}, index=agg.index)


def espn_odds(games: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frames = []
    for season in config.ESPN_ODDS_SEASONS:
        path = config.ODDS_DIR / f"espn_mlb_odds_{season}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    g = games[games["season"].isin(config.ESPN_ODDS_SEASONS)]
    if not frames:
        return pd.DataFrame(columns=["game_id"]), {"source": "ESPN odds API", "games": 0}
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["status"] == "STATUS_FINAL"].copy()
    # A book's close snapshot when it has one, else its last pre-game price.
    raw["home_c"] = raw["home_ml_close"].fillna(raw["home_ml"])
    raw["away_c"] = raw["away_ml_close"].fillna(raw["away_ml"])
    close = _consensus(raw, "home_c", "away_c")
    opening = _consensus(raw, "home_ml_open", "away_ml_open")

    events = raw.drop_duplicates("event_id")[["event_id", "date", "start_time", "home_team", "away_team"]]
    events = events.assign(date=pd.to_datetime(events["date"]),
                           home=events["home_team"].map(ESPN_TO_RETRO),
                           away=events["away_team"].map(ESPN_TO_RETRO)).dropna(subset=["home", "away"])
    # Doubleheaders: the n-th game by start time is Retrosheet game n of the day.
    events = events.sort_values("start_time")
    events["nth"] = events.groupby(["date", "home", "away"]).cumcount()
    rg = g[["game_id", "date", "home", "away"]].sort_values("game_id").copy()
    rg["nth"] = rg.groupby(["date", "home", "away"]).cumcount()
    matched = events.merge(rg, on=["date", "home", "away", "nth"], how="inner")

    wide = pd.DataFrame({
        "game_id": matched["game_id"].to_numpy(),
        "home_close_ml": close["home"].reindex(matched["event_id"]).to_numpy(),
        "away_close_ml": close["away"].reindex(matched["event_id"]).to_numpy(),
        "home_open_ml": opening["home"].reindex(matched["event_id"]).to_numpy(),
        "away_open_ml": opening["away"].reindex(matched["event_id"]).to_numpy(),
        "books_close": close["books"].reindex(matched["event_id"]).to_numpy(),
    }).dropna(subset=["home_close_ml", "away_close_ml"])
    return _validate(wide, len(g), "ESPN odds API (median across books)")


def _validate(wide: pd.DataFrame, n_games: int, source: str) -> tuple[pd.DataFrame, dict]:
    wide = wide.reset_index(drop=True)
    overround = pd.Series(implied_prob(wide["home_close_ml"]) + implied_prob(wide["away_close_ml"]),
                          index=wide.index)
    valid = overround.between(MIN_OVERROUND, MAX_OVERROUND)
    report = {
        "source": source,
        "games_in_seasons": int(n_games),
        "games_matched": int(len(wide)),
        "dropped_unrealistic_margin": int((~valid).sum()),
        "games_with_valid_closing_odds": int(valid.sum()),
        "median_overround": float(np.median(overround[valid])) if valid.any() else None,
    }
    return wide[valid].assign(odds_source=source), report


def attach_odds(games: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return games with home/away open and close moneylines, plus a QA report."""
    sbr, sbr_qa = sbr_odds(games)
    espn, espn_qa = espn_odds(games)
    wide = pd.concat([sbr, espn], ignore_index=True)
    out = games.merge(wide, on="game_id", how="left")
    return out, {"2011_2021": sbr_qa, "2022_2025": espn_qa}
