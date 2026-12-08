"""Explain the model's prediction for a past game or a new matchup.

A game from the data (Retrosheet game id = home team + yyyymmdd + game number):
    python -m mlb_model.predict PHI202510060 --home-odds 109 --away-odds -132

A new matchup, with stats as of the last day in the data:
    python -m mlb_model.predict --find snell                 # look up player ids
    python -m mlb_model.predict --matchup --date 2026-04-02 --home PHI --away LAN \\
        --home-sp luzaj001 --away-sp snelb001 --home-odds 105 --away-odds -125

For a matchup, starting lineups default to each team's most recent one; pass
--home-lineup / --away-lineup (nine comma-separated ids, batting order) to
override. The model is trained on every regular season in the data that
finished before the game.
"""

from __future__ import annotations

import argparse

import pandas as pd

from . import config, features, model as M
from .odds_math import devig, expected_value, kelly_fraction

LABELS = {
    "elo_diff": "Team strength (Elo, incl. home field)",
    "lineup_woba_diff": "Starting lineup quality (wOBA)",
    "platoon_adv_diff": "Platoon advantage vs opposing starter",
    "sp_fip_diff": "Starting pitcher FIP-type rate",
    "sp_kbb_diff": "Starting pitcher K-BB%",
    "sp_depth_diff": "Starter depth (batters faced per start)",
    "sp_rest_diff": "Starter days of rest",
    "bullpen_fip_diff": "Bullpen quality, last 40 games",
    "bullpen_fatigue_diff": "Bullpen workload, last 3 days",
}


def explain_row(train_df: pd.DataFrame, row: pd.Series, last_train: int,
                home_odds: float | None = None, away_odds: float | None = None) -> dict:
    """Probability, per-feature contributions and betting decision for one game row."""
    model = M.fit_final_model(train_df, int(last_train))
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    x = row[config.FEATURES].astype(float).to_numpy()
    contrib = lr.coef_[0] * (x - scaler.mean_) / scaler.scale_
    p_home = float(model.predict_proba(pd.DataFrame([x], columns=config.FEATURES))[:, 1][0])

    result = {
        "game_id": row["game_id"],
        "date": str(pd.Timestamp(row["date"]).date()),
        "matchup": f"{row['away']} @ {row['home']}",
        "starters": f"{row['away_sp']} (away) vs {row['home_sp']} (home)",
        "trained_through": int(last_train),
        "intercept_home_field": float(lr.intercept_[0]),
        "contributions": {LABELS[f]: float(c) for f, c in zip(config.FEATURES, contrib)},
        "p_home": p_home,
        "p_away": 1 - p_home,
    }
    if not str(row["game_id"]).startswith("SIM"):
        result["final_score"] = f"{row['away']} {row['away_score']}, {row['home']} {row['home_score']}"
    if home_odds is not None and away_odds is not None:
        p_mkt = float(devig(home_odds, away_odds, config.DEVIG_METHOD))
        ev_h = float(expected_value(p_home, home_odds))
        ev_a = float(expected_value(1 - p_home, away_odds))
        side = "home" if ev_h >= ev_a else "away"
        best_ev = max(ev_h, ev_a)
        p_side = p_home if side == "home" else 1 - p_home
        odds_side = home_odds if side == "home" else away_odds
        stake = min(config.KELLY_FRACTION * float(kelly_fraction(p_side, odds_side)), config.MAX_STAKE)
        result.update({
            "home_odds": home_odds, "away_odds": away_odds,
            "p_home_market_novig": p_mkt,
            "ev_home": ev_h, "ev_away": ev_a,
            "decision": (f"Bet {side} ({stake:.1%} of bankroll)"
                         if best_ev > config.DEFAULT_EV_THRESHOLD else
                         f"No bet: best EV {best_ev:+.1%} is below the "
                         f"{config.DEFAULT_EV_THRESHOLD:.0%} threshold"),
        })
    return result


def explain(df: pd.DataFrame, game_id: str, home_odds: float | None = None,
            away_odds: float | None = None) -> dict:
    """Explain a game that is in the data."""
    match = df[df["game_id"] == game_id]
    if match.empty:
        raise SystemExit(f"Unknown game id {game_id}")
    row = match.iloc[0]
    last_train = row["season"] if row["game_type"] == "post" else row["season"] - 1
    return explain_row(df, row, last_train, home_odds, away_odds)


# ---------------------------------------------------------------------------
# New matchups
# ---------------------------------------------------------------------------
def latest_lineup(games: pd.DataFrame, team: str) -> list[str]:
    played = games[(games["home"] == team) | (games["away"] == team)]
    if played.empty:
        raise SystemExit(f"No games found for team code {team}")
    last = played.sort_values(["date", "game_id"]).iloc[-1]
    return list(last["home_lineup"] if last["home"] == team else last["away_lineup"])


def last_completed_season(train: pd.DataFrame, game_date: pd.Timestamp) -> int:
    """Latest regular season in the data whose final game was before `game_date`."""
    ends = train[train["game_type"] == "regular"].groupby("season")["date"].max()
    done = ends[ends < game_date]
    if done.empty:
        raise SystemExit("No completed season before that date to train on")
    return int(done.index.max())


def matchup_features(games, pa, rosters, date: str, home: str, away: str, home_sp: str,
                     away_sp: str, home_lineup=None, away_lineup=None) -> tuple[pd.Series, str]:
    """Build the feature row for a game that is not in the data.

    Stats are taken as of the game date, or as of the day after the last game
    in the data if the game is later than that. Returns (row, note).
    """
    known = set(rosters["player_id"])
    for pid in [home_sp, away_sp, *(home_lineup or []), *(away_lineup or [])]:
        if pid not in known:
            raise SystemExit(f"Unknown player id {pid}; use --find <name> to look it up")
    game_date = pd.Timestamp(date)
    last_day = games["date"].max()
    as_of = min(game_date, last_day + pd.Timedelta(days=1))
    sim = {
        "game_id": f"SIM{home}{as_of:%Y%m%d}0", "game_type": "regular", "date": as_of,
        "season": as_of.year, "home": home, "away": away, "home_sp": home_sp, "away_sp": away_sp,
        "home_lineup": home_lineup or latest_lineup(games, home),
        "away_lineup": away_lineup or latest_lineup(games, away),
        "home_score": 0, "away_score": 0, "home_runs": 0, "away_runs": 0, "home_win": 0,
    }
    all_games = pd.concat([games, pd.DataFrame([sim])], ignore_index=True)
    df = features.build_features(all_games, pa, rosters)
    row = df[df["game_id"] == sim["game_id"]].iloc[0].copy()
    note = f"Stats as of {as_of.date()}"
    if game_date.year > as_of.year:
        # New season: apply Elo's between-season reversion that the data has not seen yet.
        for side in ("home", "away"):
            row[f"{side}_elo"] += config.ELO_SEASON_REVERT * (config.ELO_MEAN - row[f"{side}_elo"])
        row["elo_diff"] = row["home_elo"] + config.ELO_HFA - row["away_elo"]
        note += f" (end of the data); Elo regressed toward the mean for {game_date.year}"
    return row, note


def find_players(rosters: pd.DataFrame, text: str) -> pd.DataFrame:
    hit = rosters[rosters["name"].str.contains(text, case=False, na=False)]
    return hit.sort_values("season", ascending=False)[["player_id", "name", "team", "season", "bats", "throws"]]


def format_explanation(r: dict) -> str:
    lines = [f"{r['matchup']}  {r['date']}  ({r['game_id']})",
             f"Starters: {r['starters']}",
             f"Model trained on regular seasons {config.FIRST_MODEL_SEASON} to {r['trained_through']}"]
    if r.get("note"):
        lines.append(r["note"])
    lines += ["", "Contribution to home log-odds (positive favours the home team):",
              f"  {'Baseline: average matchup at home':45s} {r['intercept_home_field']:+.3f}"]
    for name, val in sorted(r["contributions"].items(), key=lambda kv: -abs(kv[1])):
        lines.append(f"  {name:45s} {val:+.3f}")
    lines += ["", f"Model: home {r['p_home']:.1%}  away {r['p_away']:.1%}"]
    if "p_home_market_novig" in r:
        lines += [f"Market (no-vig): home {r['p_home_market_novig']:.1%}  "
                  f"away {1 - r['p_home_market_novig']:.1%}",
                  f"EV per $1: home {r['ev_home']:+.3f}  away {r['ev_away']:+.3f}",
                  f"Model-only decision: {r['decision']}"]
    if r.get("final_score"):
        lines.append(f"Actual result: {r['final_score']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game_id", nargs="?", help="Retrosheet game id of a game in the data")
    ap.add_argument("--home-odds", type=float)
    ap.add_argument("--away-odds", type=float)
    ap.add_argument("--find", metavar="NAME", help="search player names")
    ap.add_argument("--matchup", action="store_true", help="predict a game that is not in the data")
    ap.add_argument("--date")
    ap.add_argument("--home")
    ap.add_argument("--away")
    ap.add_argument("--home-sp")
    ap.add_argument("--away-sp")
    ap.add_argument("--home-lineup", help="nine comma-separated player ids")
    ap.add_argument("--away-lineup", help="nine comma-separated player ids")
    args = ap.parse_args()
    P = config.PROCESSED_DIR

    if args.find:
        print(find_players(pd.read_parquet(P / "rosters.parquet"), args.find).head(15).to_string(index=False))
        return
    if args.matchup:
        needed = ("date", "home", "away", "home_sp", "away_sp")
        missing = [n for n in needed if getattr(args, n) is None]
        if missing:
            ap.error("--matchup needs " + ", ".join("--" + m.replace("_", "-") for m in missing))
        lineups = {}
        for side in ("home", "away"):
            raw = getattr(args, f"{side}_lineup")
            lineups[side] = raw.split(",") if raw else None
            if lineups[side] is not None and len(lineups[side]) != 9:
                ap.error(f"--{side}-lineup needs nine ids, got {len(lineups[side])}")
        games = pd.read_parquet(P / "games.parquet")
        row, note = matchup_features(
            games, pd.read_parquet(P / "pa.parquet"), pd.read_parquet(P / "rosters.parquet"),
            args.date, args.home.upper(), args.away.upper(), args.home_sp, args.away_sp,
            lineups["home"], lineups["away"])
        train = pd.read_parquet(P / "features.parquet")
        last_train = last_completed_season(train, pd.Timestamp(args.date))
        result = explain_row(train, row, last_train, args.home_odds, args.away_odds)
        result.update({"note": note, "date": str(pd.Timestamp(args.date).date()),
                       "game_id": "new matchup"})
        print(format_explanation(result))
        return
    if not args.game_id:
        ap.error("give a game id, --matchup or --find")
    df = pd.read_parquet(P / "features.parquet")
    print(format_explanation(explain(df, args.game_id, args.home_odds, args.away_odds)))


if __name__ == "__main__":
    main()
