"""Charts for the README (static PNGs, colorblind-safe palette, direct labels)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def _finish(fig, ax, name, subtitle=None, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def log_loss_by_season(table: pd.DataFrame) -> None:
    """table: columns season, series, log_loss."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for series, color, dy in (("Market closing line", ORANGE, -10), ("This model", BLUE, -7),
                              ("Elo only", AQUA, 7)):
        t = table[table["series"] == series].sort_values("season")
        if t.empty:
            continue
        ax.plot(t["season"], t["log_loss"], color=color, linewidth=2, marker="o", markersize=5)
        # The market series ends mid-chart, so label it under its lowest point.
        anchor = t.loc[t["log_loss"].idxmin()] if series.startswith("Market") else t.iloc[-1]
        ax.annotate(series, (anchor["season"], anchor["log_loss"]), xytext=(8, dy),
                    textcoords="offset points", color=INK, va="center", fontsize=9)
    ax.set_ylim(table["log_loss"].min() - 0.0025, table["log_loss"].max() + 0.001)
    ax.set_xticks(sorted(table["season"].unique()))
    ax.set_xlim(table["season"].min() - 0.5, table["season"].max() + 2.6)
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("Out-of-sample log loss by season", pad=18)
    _finish(fig, ax, "log_loss_by_season.png",
            "Each season predicted by a model trained only on earlier seasons")


def reliability(y, p_model, p_market) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    edges = np.linspace(0.2, 0.8, 13)
    for p, color, label in ((p_market, ORANGE, "Market"), (p_model, BLUE, "This model")):
        idx = np.digitize(p, edges)
        xs, ys = [], []
        for b in range(1, len(edges)):
            m = idx == b
            if m.sum() >= 100:
                xs.append(p[m].mean())
                ys.append(y[m].mean())
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, -2), textcoords="offset points",
                    color=INK, fontsize=9)
    ax.plot([0.2, 0.8], [0.2, 0.8], color=INK_2, linewidth=1, linestyle="--")
    ax.text(0.62, 0.58, "perfect calibration", color=INK_2, fontsize=8, rotation=45)
    ax.set_xlim(0.2, 0.85)
    ax.set_ylim(0.2, 0.85)
    ax.set_xlabel("Predicted home win probability")
    ax.set_ylabel("Actual home win rate")
    ax.set_title("Calibration, 2015 to 2025", pad=18)
    _finish(fig, ax, "calibration.png", "Games with closing odds, bins with at least 100 games")


def cumulative_units(curves: dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (label, bets), color in zip(curves.items(), (BLUE, ORANGE)):
        y = bets["profit"].cumsum().to_numpy()
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, color=color, linewidth=1.5)
        dy = 10 if abs(y[-1]) < 25 else 0  # lift a label that would sit on the zero line
        ax.annotate(f"{label}: {y[-1]:+.0f} units", (x[-1], y[-1]), xytext=(6, dy),
                    textcoords="offset points", color=INK, va="center", fontsize=9)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_xlabel("Bets placed (in date order)")
    ax.set_ylabel("Cumulative profit (units, 1 unit per bet)")
    ax.set_title("Flat-stake backtest, 2015 to 2025", pad=18)
    longest = max(len(b) for b in curves.values())
    ax.set_xlim(0, longest * 1.32)
    _finish(fig, ax, "backtest_units.png", "Model-only bets with EV above 2% at the quoted price; opening lines exist for 2015-2021 and 2024-2025")


def coefficients(coefs: pd.Series) -> None:
    coefs = coefs.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(coefs.index, coefs.values, color=BLUE, height=0.6)
    for name, val in coefs.items():
        ax.annotate(f"{val:+.3f}", (val, name), xytext=(4 if val >= 0 else -4, 0),
                    textcoords="offset points", ha="left" if val >= 0 else "right",
                    va="center", color=INK, fontsize=8)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_xlabel("Change in log-odds of a home win per 1 standard deviation")
    ax.set_title("What drives the model", pad=18)
    ax.margins(x=0.2)
    _finish(fig, ax, "feature_coefficients.png",
            "Standardized logistic regression coefficients, model trained 2011 to 2025",
            grid_axis="x")
