"""Odds arithmetic: conversions, removing the bookmaker margin, EV and Kelly.

Conventions
-----------
American odds  -130 means risk 130 to win 100; +110 means risk 100 to win 110.
Decimal odds   total return per 1 staked, including the stake.
Net odds  b    profit per 1 staked = decimal - 1.
                 -130 -> b = 100/130 = 0.769     +110 -> b = 110/100 = 1.10
"""

from __future__ import annotations

import numpy as np


def american_to_decimal(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds < 0, 1 + 100 / -odds, 1 + odds / 100)


def net_odds(odds):
    """Profit per unit staked (the 'b' in the Kelly formula)."""
    return american_to_decimal(odds) - 1


def implied_prob(odds):
    """Break-even probability of a price, margin included."""
    return 1 / american_to_decimal(odds)


def devig_multiplicative(home_odds, away_odds):
    """Remove the margin by scaling both implied probabilities to sum to 1.

    Returns the no-vig probability for the home team.
    """
    p_home, p_away = implied_prob(home_odds), implied_prob(away_odds)
    return p_home / (p_home + p_away)


def expected_value(p, odds):
    """Expected profit per unit staked: p * b - (1 - p)."""
    b = net_odds(odds)
    return p * b - (1 - p)


def kelly_fraction(p, odds):
    """Full-Kelly stake as a share of bankroll: (b * p - q) / b, floored at 0."""
    b = net_odds(odds)
    return np.maximum(0.0, (b * p - (1 - p)) / b)


def bet_profit(won, odds):
    """Profit per unit staked for a settled bet."""
    return np.where(won, net_odds(odds), -1.0)
