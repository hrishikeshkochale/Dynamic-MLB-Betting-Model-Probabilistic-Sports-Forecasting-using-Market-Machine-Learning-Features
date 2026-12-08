"""Walk-forward training, calibration and market blending.

Walk-forward protocol (no game is ever predicted by a model that saw it):

    for each season S:
        train on regular-season games from FIRST_MODEL_SEASON .. S-1
        predict every regular-season game of S

Calibration and the market-blend weight are then learned only from those
out-of-sample predictions in seasons before S, and applied to season S.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
def logistic_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def gbm_model():
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=200,
        l2_regularization=1.0, random_state=config.RANDOM_STATE)


@dataclass
class ModelSpec:
    name: str
    features: list[str]
    factory: Callable
    decay: float = 1.0   # training weight per season of age: decay ** (S - 1 - season)


def _fit(model, X, y, weights):
    """Fit with per-row sample weights, also when the model is a Pipeline."""
    if weights is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": weights})
    return model.fit(X, y, sample_weight=weights)


MODEL_SPECS = [
    ModelSpec("home_field_only", [], None),
    ModelSpec("elo_only", ["elo_diff"], logistic_model),
    ModelSpec("logistic_full", config.FEATURES, logistic_model, config.TRAIN_DECAY),
    ModelSpec("gbm_full", config.FEATURES, gbm_model, config.TRAIN_DECAY),
]


def walk_forward(df: pd.DataFrame, spec: ModelSpec, first_pred_season: int) -> pd.Series:
    """Out-of-sample predicted home-win probability for every regular-season game."""
    reg = df[df["game_type"] == "regular"]
    preds = pd.Series(np.nan, index=df.index, name=spec.name)
    for season in range(first_pred_season, config.LAST_SEASON + 1):
        train = reg[(reg["season"] >= config.FIRST_MODEL_SEASON) & (reg["season"] < season)]
        test = reg[reg["season"] == season]
        if test.empty:
            continue
        if spec.factory is None:  # base rate of home wins in the training seasons
            preds.loc[test.index] = train["home_win"].mean()
            continue
        model = spec.factory()
        weights = None
        if spec.decay != 1.0:
            weights = spec.decay ** (season - 1 - train["season"]).to_numpy()
        _fit(model, train[spec.features], train["home_win"], weights)
        preds.loc[test.index] = model.predict_proba(test[spec.features])[:, 1]
    return preds


def fit_final_model(df: pd.DataFrame, last_train_season: int):
    """The production model trained on every regular season up to `last_train_season`."""
    reg = df[(df["game_type"] == "regular") & (df["season"] >= config.FIRST_MODEL_SEASON)
             & (df["season"] <= last_train_season)]
    model = logistic_model()
    weights = None
    if config.TRAIN_DECAY != 1.0:
        weights = config.TRAIN_DECAY ** (last_train_season - reg["season"]).to_numpy()
    _fit(model, reg[config.FEATURES], reg["home_win"], weights)
    return model


# ---------------------------------------------------------------------------
# Calibration and blending learned from prior out-of-sample predictions
# ---------------------------------------------------------------------------
def platt_params(p, y):
    """Fit logit(p_cal) = a + b * logit(p). Returns (a, b)."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(logit(np.asarray(p)).reshape(-1, 1), np.asarray(y))
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def best_alpha(p_model, p_market, y, grid=np.linspace(0, 1, 101)):
    """Blend weight on the model that minimises log loss: a*p_model + (1-a)*p_market."""
    losses = [log_loss(y, np.clip(a * p_model + (1 - a) * p_market, EPS, 1 - EPS))
              for a in grid]
    return float(grid[int(np.argmin(losses))])


def sequential_blend(df: pd.DataFrame, p_col: str, market_col: str,
                     first_season: int) -> pd.DataFrame:
    """For each season S, learn alpha and Platt calibration on seasons < S, apply to S."""
    have = df[df[p_col].notna() & df[market_col].notna()]
    rows = []
    out = pd.DataFrame(index=df.index, columns=["alpha", "p_blend", "p_final"], dtype=float)
    for season in sorted(have["season"].unique()):
        if season < first_season:
            continue
        hist = have[have["season"] < season]
        cur = have[have["season"] == season]
        alpha = best_alpha(hist[p_col].values, hist[market_col].values, hist["home_win"].values)
        hist_blend = alpha * hist[p_col] + (1 - alpha) * hist[market_col]
        a, b = platt_params(hist_blend, hist["home_win"])
        blend = alpha * cur[p_col] + (1 - alpha) * cur[market_col]
        out.loc[cur.index, "alpha"] = alpha
        out.loc[cur.index, "p_blend"] = blend
        out.loc[cur.index, "p_final"] = sigmoid(a + b * logit(blend.values))
        rows.append({"season": int(season), "alpha": alpha, "platt_a": a, "platt_b": b,
                     "train_games": len(hist)})
    return out, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def score(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return {
        "games": int(len(y)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(np.mean((p > 0.5) == y)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
    }


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)
