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
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .odds_math import implied_prob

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


def attach_odds(games: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return games with home/away open and close moneylines, plus a QA report."""
    team_rows = load_team_rows()
    g = games[games["season"].isin(config.ODDS_SEASONS)]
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

    overround = pd.Series(implied_prob(wide["home_close_ml"]) + implied_prob(wide["away_close_ml"]),
                          index=wide.index)
    valid = overround.between(MIN_OVERROUND, MAX_OVERROUND)
    report = {
        "regular_and_post_games_in_odds_seasons": int(len(g)),
        "games_matched_both_teams": int(len(wide)),
        "dropped_unrealistic_margin": int((~valid).sum()),
        "games_with_valid_closing_odds": int(valid.sum()),
        "median_overround": float(np.median(overround[valid])),
    }
    out = games.merge(wide[valid], on="game_id", how="left")
    return out, report
