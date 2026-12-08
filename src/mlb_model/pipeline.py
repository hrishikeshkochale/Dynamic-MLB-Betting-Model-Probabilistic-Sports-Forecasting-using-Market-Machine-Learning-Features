"""Run the whole project end to end and write every result to reports/.

    python -m mlb_model.pipeline            # parse, build features, evaluate, report
    python -m mlb_model.pipeline --download # fetch raw data first

Steps
1. Parse Retrosheet event files -> games, plate appearances, rosters
2. Build pre-game features (Elo, lineup, starters, bullpen)
3. Attach and clean historical moneylines (2011-2021 SBR, 2022-2025 ESPN)
4. Settings experiment: choose on 2015-2019, confirm on 2020-2025
5. Walk-forward predictions for every season 2013-2025
6. Compare against baselines and the closing market
7. Learn market blend + calibration sequentially, then backtest bets
8. Ablation, coefficients, charts and a worked example
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import backtest as B
from . import config, download, experiments, features, odds, predict, report, retrosheet
from . import model as M
from .odds_math import devig, expected_value, implied_prob

PRED_START = 2013   # first season with out-of-sample predictions (feeds calibration)
CASE_GAME = "PHI202510060"   # 2025 NLDS Game 2, Dodgers at Phillies
CASE_ODDS = {"home": 109, "away": -132}  # DraftKings pre-game line reported Oct 6, 2025


def build_data() -> pd.DataFrame:
    games, pa, rosters = retrosheet.build_tables()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(config.PROCESSED_DIR / "games.parquet")
    pa.to_parquet(config.PROCESSED_DIR / "pa.parquet")
    rosters.to_parquet(config.PROCESSED_DIR / "rosters.parquet")
    reg = games[games["game_type"] == "regular"]
    parsed_ok = ((reg["home_runs"] == reg["home_score"]) & (reg["away_runs"] == reg["away_score"]))
    df = features.build_features(games, pa, rosters)
    df, odds_qa = odds.attach_odds(df)

    # Settings experiment (needs the one-year feature set as the v4.0 baseline)
    odds_cols = df[["game_id", "home_close_ml", "away_close_ml", "home_open_ml", "away_open_ml"]]
    one_year = experiments.build_one_year_features(games, pa, rosters, odds_cols)
    table, chosen, devig_table = experiments.run(df, one_year, PRED_START)
    table.to_csv(config.REPORTS_DIR / "experiments.csv", index=False)
    devig_table.to_csv(config.REPORTS_DIR / "devig_comparison.csv", index=False)
    expected = {"year_weights": tuple(config.PLAYER_YEAR_WEIGHTS), "features": config.FEATURES,
                "decay": config.TRAIN_DECAY, "devig": config.DEVIG_METHOD}
    got = {**chosen, "year_weights": tuple(chosen["year_weights"])}
    if got != expected:
        print(f"WARNING: the experiment now selects {got}; config.py says {expected}. "
              "Update config.py to match.")

    df["p_market"] = devig(df["home_close_ml"].to_numpy(), df["away_close_ml"].to_numpy(),
                           config.DEVIG_METHOD)
    overround_open = implied_prob(df["home_open_ml"]) + implied_prob(df["away_open_ml"])
    open_ok = (overround_open >= 1.0) & (overround_open <= 1.10)
    p_open = devig(df["home_open_ml"].fillna(-110).to_numpy(), df["away_open_ml"].fillna(-110).to_numpy(),
                   config.DEVIG_METHOD)
    df["p_market_open"] = np.where(open_ok, p_open, np.nan)
    df.to_parquet(config.PROCESSED_DIR / "features.parquet")
    qa = {
        "seasons": f"{config.FIRST_SEASON}-{config.LAST_SEASON}",
        "games_parsed": int(len(games)),
        "plate_appearances_parsed": int(len(pa)),
        "regular_season_score_reconstruction_match": float(parsed_ok.mean()),
        "odds": odds_qa,
    }
    (config.REPORTS_DIR / "data_quality.json").write_text(json.dumps(qa, indent=2))
    return df


def evaluate(df: pd.DataFrame) -> dict:
    R = config.REPORTS_DIR
    for spec in M.MODEL_SPECS:
        df[f"p_{spec.name}"] = M.walk_forward(df, spec, PRED_START)
    p_cols = {"Home field only": "p_home_field_only", "Elo only": "p_elo_only",
              "This model (logistic)": "p_logistic_full", "Gradient boosting": "p_gbm_full"}

    reg = df[(df["game_type"] == "regular") & (df["season"] >= config.FIRST_TEST_SEASON)]
    with_odds = reg[reg["p_market"].notna()]
    rows = []
    for name, col in p_cols.items():
        rows.append({"sample": "All games 2015-2025", "model": name, **M.score(reg["home_win"], reg[col]),
                     "ece": M.expected_calibration_error(reg["home_win"], reg[col])})
    samples = {"Games with odds 2015-2025": with_odds,
               "Games with odds 2015-2021 (SBR)": with_odds[with_odds["season"] <= 2021],
               "Games with odds 2022-2025 (ESPN)": with_odds[with_odds["season"] >= 2022]}
    for sample, part in samples.items():
        for name, col in {**p_cols, "Market closing line (no-vig)": "p_market"}.items():
            rows.append({"sample": sample, "model": name, **M.score(part["home_win"], part[col]),
                         "ece": M.expected_calibration_error(part["home_win"], part[col])})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(R / "model_comparison.csv", index=False)

    # Per-season log loss
    season_rows = []
    for season, g in reg.groupby("season"):
        for name, col in (("This model", "p_logistic_full"), ("Elo only", "p_elo_only")):
            season_rows.append({"season": season, "series": name, **M.score(g["home_win"], g[col])})
        go = g[g["p_market"].notna()]
        if len(go):
            season_rows.append({"season": season, "series": "Market closing line",
                                **M.score(go["home_win"], go["p_market"])})
            season_rows.append({"season": season, "series": "This model (odds games)",
                                **M.score(go["home_win"], go["p_logistic_full"])})
    season_table = pd.DataFrame(season_rows)
    season_table.to_csv(R / "season_metrics.csv", index=False)

    # Market blend learned season by season
    blend, params = M.sequential_blend(df, "p_logistic_full", "p_market", config.FIRST_TEST_SEASON)
    for col in blend.columns:
        df[col] = blend[col]
    params.to_csv(R / "blend_params.csv", index=False)
    fin = df[df["p_final"].notna()]
    blend_scores = {name: M.score(fin["home_win"], fin[col]) for name, col in
                    (("market", "p_market"), ("model", "p_logistic_full"),
                     ("blend_then_calibrated", "p_final"))}

    # Betting at the closing line
    close_tables = pd.concat([
        B.threshold_table(with_odds, "p_logistic_full", "home_close_ml", "away_close_ml",
                          "Model only, closing line"),
        B.threshold_table(df[df["p_final"].notna()], "p_final", "home_close_ml", "away_close_ml",
                          "Market blend, closing line"),
    ], ignore_index=True).drop(columns=["avg_clv", "share_beating_close"], errors="ignore")
    close_tables.to_csv(R / "backtest_closing_line.csv", index=False)

    # Betting at the opening line, with closing-line value. The open-time model
    # drops lineup features because lineups are usually announced after the open.
    open_feats = [f for f in config.FEATURES if f not in ("lineup_woba_diff", "platoon_adv_diff")]
    open_feats = open_feats or ["elo_diff"]
    df["p_open_time_model"] = M.walk_forward(
        df, M.ModelSpec("open_time", open_feats, M.logistic_model), PRED_START)
    op = reg[reg["p_market_open"].notna() & reg["p_market"].notna()].copy()
    op["p_open_time_model"] = df.loc[op.index, "p_open_time_model"]
    open_tables = pd.concat([
        B.threshold_table(op, "p_logistic_full", "home_open_ml", "away_open_ml",
                          "Full model (incl. lineups), opening line"),
        B.threshold_table(op, "p_open_time_model", "home_open_ml", "away_open_ml",
                          "Open-time model (no lineups), opening line"),
    ], ignore_index=True)
    open_tables.to_csv(R / "backtest_opening_line.csv", index=False)
    open_scores = {"opening_line_novig": M.score(op["home_win"], op["p_market_open"]),
                   "closing_line_novig": M.score(op["home_win"], op["p_market"]),
                   "full_model": M.score(op["home_win"], op["p_logistic_full"]),
                   "open_time_model": M.score(op["home_win"], op["p_open_time_model"])}

    # Ablation: drop one feature at a time
    base_ll = M.score(reg["home_win"], reg["p_logistic_full"])["log_loss"]
    abl = []
    for f in config.FEATURES:
        spec = M.ModelSpec(f"no_{f}", [c for c in config.FEATURES if c != f], M.logistic_model)
        p = M.walk_forward(df, spec, config.FIRST_TEST_SEASON)
        ll = M.score(reg["home_win"], p.loc[reg.index])["log_loss"]
        abl.append({"feature_removed": f, "log_loss": ll, "change_vs_full": ll - base_ll})
    ablation = pd.DataFrame(abl).sort_values("change_vs_full", ascending=False)
    ablation.to_csv(R / "ablation.csv", index=False)

    # Final model coefficients (trained through 2025)
    final = M.fit_final_model(df, config.LAST_SEASON)
    lr = final.named_steps["logisticregression"]
    coefs = pd.Series(lr.coef_[0], index=config.FEATURES, name="coef_per_sd")
    coefs.to_frame().assign(intercept=lr.intercept_[0]).to_csv(R / "coefficients.csv")

    # 2025 out-of-sample predictions, for anyone who wants to inspect games
    cols = ["game_id", "date", "away", "home", "away_sp", "home_sp", "away_score", "home_score",
            "home_win", "p_elo_only", "p_logistic_full"]
    df.loc[(df["season"] == config.LAST_SEASON) & (df["game_type"] == "regular"), cols] \
        .to_csv(R / "predictions_2025.csv", index=False, float_format="%.4f")

    # Charts
    chart_table = season_table[season_table["series"].isin(
        ["This model", "Elo only", "Market closing line"])]
    report.log_loss_by_season(chart_table)
    report.reliability(with_odds["home_win"].to_numpy(), with_odds["p_logistic_full"].to_numpy(),
                       with_odds["p_market"].to_numpy())
    thr = config.DEFAULT_EV_THRESHOLD
    report.cumulative_units({
        "Closing line": B.choose_bets(with_odds, "p_logistic_full", "home_close_ml", "away_close_ml", thr),
        "Opening line": B.choose_bets(op, "p_logistic_full", "home_open_ml", "away_open_ml", thr),
    })
    report.coefficients(coefs.rename(index=predict.LABELS))

    # Worked example
    case = predict.explain(df, CASE_GAME, CASE_ODDS["home"], CASE_ODDS["away"])
    # Production rule: apply the most recently learned blend weight and calibration.
    last = params.iloc[-1]
    blended = last["alpha"] * case["p_home"] + (1 - last["alpha"]) * case["p_home_market_novig"]
    p_final = float(M.sigmoid(last["platt_a"] + last["platt_b"] * M.logit(blended)))
    ev_h = float(expected_value(p_final, CASE_ODDS["home"]))
    ev_a = float(expected_value(1 - p_final, CASE_ODDS["away"]))
    case.update({"blend_alpha": float(last["alpha"]), "p_home_final": p_final,
                 "ev_home_final": ev_h, "ev_away_final": ev_a,
                 "decision_final": ("No bet" if max(ev_h, ev_a) <= config.DEFAULT_EV_THRESHOLD
                                    else f"Bet {'home' if ev_h >= ev_a else 'away'}")})
    text = predict.format_explanation(case) + (
        f"\n\nProduction rule (blend weight alpha = {case['blend_alpha']:.2f}, "
        f"learned on {int(last['train_games'])} earlier games, then calibrated):\n"
        f"Final: home {p_final:.1%}  away {1 - p_final:.1%}\n"
        f"EV per $1: home {ev_h:+.3f}  away {ev_a:+.3f}\n"
        f"Decision: {case['decision_final']}\n")
    (R / "case_study_2025_nlds_game2.txt").write_text(text)

    summary = {
        "data_quality": json.loads((R / "data_quality.json").read_text()),
        "model_comparison": comparison.to_dict(orient="records"),
        "experiments": pd.read_csv(R / "experiments.csv").to_dict(orient="records"),
        "settings": {"player_year_weights": list(config.PLAYER_YEAR_WEIGHTS),
                     "features": config.FEATURES, "train_decay": config.TRAIN_DECAY,
                     "devig_method": config.DEVIG_METHOD},
        "blend_alpha_by_season": params[["season", "alpha"]].to_dict(orient="records"),
        "blend_scores": blend_scores,
        "opening_line_scores": open_scores,
        "case_study": case,
    }
    (R / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch raw data first")
    args = ap.parse_args()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.download:
        download.main([])
    df = build_data()
    summary = evaluate(df)
    comp = pd.DataFrame(summary["model_comparison"])
    print(comp[["sample", "model", "games", "log_loss", "brier", "accuracy"]].round(4).to_string(index=False))
    print(f"\nReports written to {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
