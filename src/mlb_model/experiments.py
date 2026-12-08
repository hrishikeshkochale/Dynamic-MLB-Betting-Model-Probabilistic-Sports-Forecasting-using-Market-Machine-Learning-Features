"""Choose model settings without peeking at the test years.

Protocol (fixed before any variant was scored):
* Every variant is scored walk-forward, exactly like the main model.
* Selection window: 2015-2019. A change is adopted only if it lowers log loss
  there compared with the v4.0 baseline.
* Confirmation window: 2020-2025. Reported afterwards, never used to choose.

Candidates
1. Three-year player weights (Marcel 5/4/3) instead of one 365-day window
2. Recency-weighted training: each season weighted decay ** age
3. Dropping the three features with no measurable value in v4.0
4. Margin removal for the market: multiplicative, power or Shin
"""

from __future__ import annotations

import pandas as pd

from . import config, features, model as M
from .odds_math import devig_multiplicative, devig_power, devig_shin

SELECTION = range(2015, 2020)
CONFIRMATION = range(2020, config.LAST_SEASON + 1)
LOW_VALUE = config.LOW_VALUE_FEATURES
DECAYS = [0.85, 0.70]


def _window_scores(df, p, label, change):
    reg = df[df["game_type"] == "regular"]
    row = {"variant": label, "change": change}
    for name, seasons in (("selection_2015_2019", SELECTION), ("confirmation_2020_2025", CONFIRMATION)):
        part = reg[reg["season"].isin(seasons)]
        row[f"log_loss_{name}"] = M.score(part["home_win"], p.loc[part.index])["log_loss"]
    return row


def run(df_marcel: pd.DataFrame, df_one_year: pd.DataFrame, start: int):
    """Score every candidate. Returns (variant table, chosen settings, margin-removal table)."""
    feats = config.ALL_FEATURES
    variants = {
        "v4.0 baseline": (df_one_year, feats, 1.0, "one-year windows, 9 features, equal season weights"),
        "Three-year player weights": (df_marcel, feats, 1.0, "Marcel 5/4/3 weights over three years"),
        "Drop low-value features": (df_one_year, [f for f in feats if f not in LOW_VALUE], 1.0,
                                    "remove platoon, starter rest, bullpen workload"),
    }
    for d in DECAYS:
        variants[f"Recency-weighted training {d:.2f}"] = (df_one_year, feats, d,
                                                          f"season weight {d:.2f} ** age")
    rows, preds = [], {}
    for label, (df, f, decay, change) in variants.items():
        p = M.walk_forward(df, M.ModelSpec(label, f, M.logistic_model, decay), start)
        preds[label] = p
        rows.append(_window_scores(df, p, label, change))
    table = pd.DataFrame(rows)
    base = table.set_index("variant").loc["v4.0 baseline", "log_loss_selection_2015_2019"]
    table["selection_change_vs_v40"] = table["log_loss_selection_2015_2019"] - base

    sel = table.set_index("variant")["selection_change_vs_v40"]
    chosen = {
        "year_weights": config.PLAYER_YEAR_WEIGHTS if sel["Three-year player weights"] < 0
        else config.V40_YEAR_WEIGHTS,
        "features": [f for f in feats if f not in LOW_VALUE] if sel["Drop low-value features"] < 0
        else list(feats),
    }
    best_decay = min(DECAYS, key=lambda d: sel[f"Recency-weighted training {d:.2f}"])
    chosen["decay"] = best_decay if sel[f"Recency-weighted training {best_decay:.2f}"] < 0 else 1.0

    # The combination of every adopted change, scored the same way.
    df_final = df_marcel if chosen["year_weights"] == config.PLAYER_YEAR_WEIGHTS else df_one_year
    p = M.walk_forward(df_final, M.ModelSpec("final", chosen["features"], M.logistic_model,
                                             chosen["decay"]), start)
    final = _window_scores(df_final, p, "v4.1 (all adopted changes)", "combination of adopted changes")
    final["selection_change_vs_v40"] = final["log_loss_selection_2015_2019"] - base
    table = pd.concat([table, pd.DataFrame([final])], ignore_index=True)
    table["adopted"] = table["variant"].map({
        "Three-year player weights": chosen["year_weights"] == config.PLAYER_YEAR_WEIGHTS,
        "Drop low-value features": chosen["features"] != list(feats),
        **{f"Recency-weighted training {d:.2f}": chosen["decay"] == d for d in DECAYS},
    })

    # Market: which margin-removal method is most accurate on 2015-2019?
    odds_games = df_final[(df_final["game_type"] == "regular") & df_final["home_close_ml"].notna()]
    devig_rows = []
    for name, fn in (("multiplicative", devig_multiplicative), ("power", devig_power), ("shin", devig_shin)):
        p_mkt = pd.Series(fn(odds_games["home_close_ml"].to_numpy(), odds_games["away_close_ml"].to_numpy()),
                          index=odds_games.index)
        row = {"method": name}
        for wname, seasons in (("selection_2015_2019", SELECTION), ("confirmation_2020_2025", CONFIRMATION)):
            part = odds_games[odds_games["season"].isin(seasons)]
            row[f"log_loss_{wname}"] = M.score(part["home_win"], p_mkt.loc[part.index])["log_loss"]
        devig_rows.append(row)
    devig = pd.DataFrame(devig_rows)
    chosen["devig"] = devig.sort_values("log_loss_selection_2015_2019").iloc[0]["method"]
    return table, chosen, devig


def build_one_year_features(games, pa, rosters, odds_columns: pd.DataFrame) -> pd.DataFrame:
    """v4.0-style features (single 365-day window) with the same odds attached."""
    df = features.build_features(games, pa, rosters, year_weights=config.V40_YEAR_WEIGHTS)
    return df.merge(odds_columns, on="game_id", how="left")
