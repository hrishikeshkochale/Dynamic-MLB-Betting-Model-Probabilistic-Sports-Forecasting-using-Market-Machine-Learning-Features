"""Explain the model's prediction for one game.

Usage:
    python -m mlb_model.predict PHI202510060 --home-odds 109 --away-odds -132

The game id is Retrosheet's: home team code + yyyymmdd + game number
(0 for a single game). The model is trained on every regular season that
finished before the game's season (or on the same season for postseason games).
"""

from __future__ import annotations

import argparse

import pandas as pd

from . import config, model as M
from .odds_math import devig_multiplicative, expected_value, kelly_fraction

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


def explain(df: pd.DataFrame, game_id: str, home_odds: float | None = None,
            away_odds: float | None = None) -> dict:
    row = df[df["game_id"] == game_id]
    if row.empty:
        raise SystemExit(f"Unknown game id {game_id}")
    row = row.iloc[0]
    last_train = row["season"] if row["game_type"] == "post" else row["season"] - 1
    model = M.fit_final_model(df, int(last_train))
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    x = row[config.FEATURES].astype(float).to_numpy()
    z = (x - scaler.mean_) / scaler.scale_
    contrib = lr.coef_[0] * z
    p_home = float(model.predict_proba(pd.DataFrame([x], columns=config.FEATURES))[:, 1][0])

    result = {
        "game_id": game_id,
        "date": str(row["date"].date()),
        "matchup": f"{row['away']} @ {row['home']}",
        "starters": f"{row['away_sp']} (away) vs {row['home_sp']} (home)",
        "trained_through": int(last_train),
        "intercept_home_field": float(lr.intercept_[0]),
        "contributions": {LABELS[f]: float(c) for f, c in zip(config.FEATURES, contrib)},
        "p_home": p_home,
        "p_away": 1 - p_home,
        "final_score": f"{row['away']} {row['away_score']}, {row['home']} {row['home_score']}",
    }
    if home_odds is not None and away_odds is not None:
        p_mkt = float(devig_multiplicative(home_odds, away_odds))
        ev_h, ev_a = float(expected_value(p_home, home_odds)), float(expected_value(1 - p_home, away_odds))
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


def format_explanation(r: dict) -> str:
    lines = [f"{r['matchup']}  {r['date']}  ({r['game_id']})",
             f"Starters: {r['starters']}",
             f"Model trained on regular seasons {config.FIRST_MODEL_SEASON} to {r['trained_through']}",
             "",
             "Contribution to home log-odds (positive favours the home team):",
             f"  {'Baseline: average matchup at home':45s} {r['intercept_home_field']:+.3f}"]
    for name, val in sorted(r["contributions"].items(), key=lambda kv: -abs(kv[1])):
        lines.append(f"  {name:45s} {val:+.3f}")
    lines += ["", f"Model: home {r['p_home']:.1%}  away {r['p_away']:.1%}"]
    if "p_home_market_novig" in r:
        lines += [f"Market (no-vig): home {r['p_home_market_novig']:.1%}  "
                  f"away {1 - r['p_home_market_novig']:.1%}",
                  f"EV per $1: home {r['ev_home']:+.3f}  away {r['ev_away']:+.3f}",
                  f"Model-only decision: {r['decision']}"]
    lines.append(f"Actual result: {r['final_score']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game_id")
    ap.add_argument("--home-odds", type=float)
    ap.add_argument("--away-odds", type=float)
    args = ap.parse_args()
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    print(format_explanation(explain(df, args.game_id, args.home_odds, args.away_odds)))


if __name__ == "__main__":
    main()
