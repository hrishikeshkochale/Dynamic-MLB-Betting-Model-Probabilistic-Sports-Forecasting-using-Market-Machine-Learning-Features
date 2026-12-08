import numpy as np
import pytest

from mlb_model.odds_math import (american_to_decimal, bet_profit, devig_multiplicative,
                                 expected_value, implied_prob, kelly_fraction, net_odds)


def test_american_to_decimal():
    assert american_to_decimal(-130) == pytest.approx(1 + 100 / 130)
    assert american_to_decimal(110) == pytest.approx(2.10)
    assert american_to_decimal(100) == pytest.approx(2.0)


def test_net_odds_for_favourite_is_below_one():
    # The v3.1 prototype used b = 1.30 for -130, which overstated every favourite's EV.
    assert net_odds(-130) == pytest.approx(0.769, abs=1e-3)
    assert net_odds(150) == pytest.approx(1.50)


def test_implied_and_devig():
    assert implied_prob(-130) == pytest.approx(130 / 230)
    p_home = devig_multiplicative(-130, 110)
    p_away = devig_multiplicative(110, -130)
    assert p_home + p_away == pytest.approx(1.0)
    assert p_home < implied_prob(-130)  # removing the margin lowers both sides


def test_fair_bet_has_zero_ev_and_zero_kelly():
    p = implied_prob(-130)
    assert expected_value(p, -130) == pytest.approx(0.0, abs=1e-12)
    assert kelly_fraction(p, -130) == pytest.approx(0.0, abs=1e-12)


def test_corrected_readme_example():
    # p = 0.6035 on -130: EV = p*b - (1-p), Kelly = EV / b
    p = 0.7 * 0.62 + 0.3 * (130 / 230)
    assert p == pytest.approx(0.6035, abs=1e-4)
    ev = expected_value(p, -130)
    assert ev == pytest.approx(0.0677, abs=1e-3)
    assert kelly_fraction(p, -130) == pytest.approx(ev / net_odds(-130))


def test_kelly_never_negative():
    assert kelly_fraction(0.30, -200) == 0.0


def test_bet_profit():
    np.testing.assert_allclose(bet_profit(np.array([True, False]), np.array([-130, 110])),
                               [100 / 130, -1.0])
