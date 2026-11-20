import math

import pytest

from bsm import price, delta, gamma, vega, theta, rho, IV

# Base case: Hull, Options, Futures, and Other Derivatives, Example 15.6
S, K, r, T, z = 42, 40, 0.10, 0.5, 0.20
h = 1e-4


def test_price_matches_textbook():
    assert price(S, K, r, T, z) == pytest.approx(4.76, abs=0.01)


def test_deep_itm_delta_near_one():
    assert abs(delta(150, 100, 0.05, 1, 0.2) - 1) < 0.05


def test_price_within_no_arbitrage_bounds():
    c = price(S, K, r, T, z)
    assert max(S - K * math.exp(-r * T), 0) <= c <= S


def test_delta_is_dprice_dS():
    fd = (price(S + h, K, r, T, z) - price(S - h, K, r, T, z)) / (2 * h)
    assert delta(S, K, r, T, z) == pytest.approx(fd, rel=1e-5)


def test_gamma_is_ddelta_dS():
    fd = (delta(S + h, K, r, T, z) - delta(S - h, K, r, T, z)) / (2 * h)
    assert gamma(S, K, r, T, z) == pytest.approx(fd, rel=1e-5)


def test_vega_is_dprice_dvol_per_point():
    fd = (price(S, K, r, T, z + h) - price(S, K, r, T, z - h)) / (2 * h) / 100
    assert vega(S, K, r, T, z) == pytest.approx(fd, rel=1e-5)


def test_theta_is_minus_dprice_dT():
    fd = -(price(S, K, r, T + h, z) - price(S, K, r, T - h, z)) / (2 * h)
    assert theta(S, K, r, T, z) == pytest.approx(fd, rel=1e-5)


def test_rho_is_dprice_dr_per_point():
    fd = (price(S, K, r + h, T, z) - price(S, K, r - h, T, z)) / (2 * h) / 100
    assert rho(S, K, r, T, z) == pytest.approx(fd, rel=1e-5)


@pytest.mark.parametrize("strike", [30, 38, 40, 42, 50, 60])
@pytest.mark.parametrize("vol", [0.1, 0.3, 0.8])
def test_iv_recovers_input_vol(strike, vol):
    mp = price(S, strike, r, T, vol)
    assert IV(S, strike, r, T, mp) == pytest.approx(vol, abs=1e-6)


def test_iv_none_below_intrinsic():
    assert IV(S, K, r, T, mp=0.5) is None


@pytest.mark.parametrize("bad", [dict(T=0), dict(z=0), dict(T=-1)])
def test_bad_inputs_raise(bad):
    args = dict(S=S, K=K, r=r, T=T, z=z) | bad
    with pytest.raises(ValueError):
        price(**args)
