"""Betting simulation on out-of-sample probabilities.

Rules (identical for every strategy):
* For each game, compute EV for both sides at the offered price and pick the
  side with the higher EV.
* Bet only when that EV is above the threshold.
* Flat staking: 1 unit per bet (clean ROI that is easy to compare).
* Kelly staking: half Kelly, capped at MAX_STAKE of the current bankroll,
  bankroll compounds game by game in date order.
* ROI uncertainty: bootstrap over bets (2,000 resamples, 95% interval).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .odds_math import american_to_decimal, bet_profit, expected_value, kelly_fraction


def choose_bets(df: pd.DataFrame, p_col: str, home_odds_col: str, away_odds_col: str,
                threshold: float) -> pd.DataFrame:
    p = df[p_col].to_numpy()
    ho, ao = df[home_odds_col].to_numpy(), df[away_odds_col].to_numpy()
    ev_home, ev_away = expected_value(p, ho), expected_value(1 - p, ao)
    pick_home = ev_home >= ev_away
    bets = pd.DataFrame({
        "game_id": df["game_id"].to_numpy(),
        "date": df["date"].to_numpy(),
        "season": df["season"].to_numpy(),
        "side": np.where(pick_home, "home", "away"),
        "p_side": np.where(pick_home, p, 1 - p),
        "odds": np.where(pick_home, ho, ao),
        "ev": np.where(pick_home, ev_home, ev_away),
        "won": np.where(pick_home, df["home_win"] == 1, df["home_win"] == 0),
    })
    if "p_market" in df:
        # No-vig closing probability of the chosen side, for closing-line value.
        bets["p_close_side"] = np.where(pick_home, df["p_market"], 1 - df["p_market"])
    bets = bets[bets["ev"] > threshold].sort_values(["date", "game_id"]).reset_index(drop=True)
    bets["profit"] = bet_profit(bets["won"].to_numpy(), bets["odds"].to_numpy())
    return bets


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = config.RANDOM_STATE):
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def kelly_bankroll(bets: pd.DataFrame, start: float = 1.0) -> np.ndarray:
    bankroll = start
    path = []
    for p, odds, won in zip(bets["p_side"], bets["odds"], bets["won"]):
        stake = min(config.KELLY_FRACTION * float(kelly_fraction(p, odds)), config.MAX_STAKE)
        stake *= bankroll
        bankroll += stake * (american_to_decimal(odds) - 1 if won else -1)
        path.append(bankroll)
    return np.array(path)


def summarize(bets: pd.DataFrame) -> dict:
    if bets.empty:
        return {"bets": 0}
    lo, hi = bootstrap_ci(bets["profit"].to_numpy())
    out = {
        "bets": int(len(bets)),
        "win_rate": float(bets["won"].mean()),
        "avg_odds_decimal": float(american_to_decimal(bets["odds"]).mean()),
        "avg_model_ev": float(bets["ev"].mean()),
        "units_profit": float(bets["profit"].sum()),
        "roi": float(bets["profit"].mean()),
        "roi_ci_low": lo,
        "roi_ci_high": hi,
        "half_kelly_final_bankroll": float(kelly_bankroll(bets)[-1]),
    }
    if "p_close_side" in bets:
        clv = bets["p_close_side"] * american_to_decimal(bets["odds"]) - 1
        out["avg_clv"] = float(clv.mean())
        out["share_beating_close"] = float((clv > 0).mean())
    return out


def threshold_table(df, p_col, home_odds_col, away_odds_col, label) -> pd.DataFrame:
    rows = []
    for thr in config.EV_THRESHOLDS:
        s = summarize(choose_bets(df, p_col, home_odds_col, away_odds_col, thr))
        rows.append({"strategy": label, "ev_threshold": thr, **s})
    return pd.DataFrame(rows)
