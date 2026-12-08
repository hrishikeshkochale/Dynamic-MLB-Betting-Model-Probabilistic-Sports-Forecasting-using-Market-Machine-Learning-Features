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


def decimal_to_american(dec):
    dec = np.asarray(dec, dtype=float)
    return np.where(dec >= 2, (dec - 1) * 100, -100 / (dec - 1))


def devig_power(home_odds, away_odds, tol: float = 1e-10):
    """Power method: find k so that p_home**k + p_away**k = 1.

    Raising to a power > 1 shrinks longshots more than favourites, a simple
    correction for the favourite-longshot bias.
    """
    ph, pa = np.atleast_1d(implied_prob(home_odds)), np.atleast_1d(implied_prob(away_odds))
    lo, hi = np.full(ph.shape, 1.0), np.full(ph.shape, 3.0)
    for _ in range(100):
        k = (lo + hi) / 2
        too_big = ph ** k + pa ** k > 1
        lo, hi = np.where(too_big, k, lo), np.where(too_big, hi, k)
        if np.all(hi - lo < tol):
            break
    out = ph ** ((lo + hi) / 2)
    return out if out.size > 1 else float(out[0])


def devig_shin(home_odds, away_odds, tol: float = 1e-10):
    """Shin's method: models the margin as protection against insider bettors.

    For implied probabilities q_i with booksum B, the fair probability is
    p_i = (sqrt(z^2 + 4 (1 - z) q_i^2 / B) - z) / (2 (1 - z)),
    with z (the insider share) chosen so the p_i sum to 1.
    """
    qh, qa = np.atleast_1d(implied_prob(home_odds)), np.atleast_1d(implied_prob(away_odds))
    book = qh + qa

    def fair(q, z):
        return (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / book) - z) / (2 * (1 - z))

    lo, hi = np.zeros(qh.shape), np.full(qh.shape, 0.5)
    for _ in range(100):
        z = (lo + hi) / 2
        too_big = fair(qh, z) + fair(qa, z) > 1
        lo, hi = np.where(too_big, z, lo), np.where(too_big, hi, z)
        if np.all(hi - lo < tol):
            break
    z = (lo + hi) / 2
    ph, pa = fair(qh, z), fair(qa, z)
    out = ph / (ph + pa)
    return out if out.size > 1 else float(out[0])


def devig(home_odds, away_odds, method: str = "multiplicative"):
    """No-vig home probability using the named method."""
    fn = {"multiplicative": devig_multiplicative, "power": devig_power, "shin": devig_shin}[method]
    return fn(home_odds, away_odds)
