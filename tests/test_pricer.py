"""Tests against the worked examples of Columbia's FE&RM course
(Haugh & Iyengar) and against Black-Scholes."""

import math

import numpy as np
import pytest

from binomial_pricer import (
    BinomialModel,
    bs_call,
    bs_put,
    implied_vol,
    price_option,
    price_option_on_futures,
    replicating_strategy,
)

COURSE = dict(S0=100.0, u=1.07, R=1.01, n=3)


def test_one_period_call_k102():
    m = BinomialModel(100, 1.07, 1.01, 1)
    assert price_option(m, 102, "call")["price"] == pytest.approx(2.76, abs=0.005)


def test_european_call_three_periods():
    res = price_option(BinomialModel(**COURSE), 100, "call")
    assert res["price"] == pytest.approx(6.57, abs=0.005)
    # terminal payoffs 22.5, 7, 0, 0
    np.testing.assert_allclose(res["lattice"][3], [0, 0, 7.0, 22.5], atol=0.01)


def test_american_put_three_periods_and_early_exercise_node():
    res = price_option(BinomialModel(**COURSE), 100, "put", "american")
    assert res["price"] == pytest.approx(3.82, abs=0.005)
    # only node where early exercise is optimal: t=2 after two down moves
    flagged = [(t, j) for t, e in enumerate(res["exercise"]) for j in np.flatnonzero(e)]
    assert flagged == [(2, 0)]
    assert res["lattice"][2][0] == pytest.approx(12.66, abs=0.005)


def test_american_call_without_dividends_equals_european():
    m = BinomialModel(**COURSE)
    eu = price_option(m, 100, "call")["price"]
    am = price_option(m, 100, "call", "american")["price"]
    assert am == pytest.approx(eu, abs=1e-12)


def test_replicating_strategy_matches_slides_and_is_self_financing():
    m = BinomialModel(**COURSE)
    res = price_option(m, 100, "call")
    strat = replicating_strategy(m, res["lattice"])
    # slides: t=0 [.598, -53.25]; t=1 [.305, -26.11] and [.802, -74.84]
    np.testing.assert_allclose(strat[0][0], [0.598, -53.25], atol=0.01)
    np.testing.assert_allclose(strat[1][0], [0.305, -26.11], atol=0.01)
    np.testing.assert_allclose(strat[1][1], [0.802, -74.84], atol=0.01)
    # initial cost of the strategy == option price
    x, y = strat[0][0]
    assert x * m.S0 + y == pytest.approx(res["price"], abs=1e-9)
    # value at each node == option value, and rebalancing costs nothing
    for t in range(1, m.n):
        S, B = m.stock_nodes(t), m.R**t
        value_after = strat[t][:, 0] * S + strat[t][:, 1] * B
        np.testing.assert_allclose(value_after, res["lattice"][t], atol=1e-9)
        # self-financing: the portfolio carried from t-1 is worth, at node j
        # of time t, exactly the option value (reached by an up move from
        # parent j-1 or a down move from parent j), so rebalancing costs nothing.
        for j in range(t + 1):
            for parent in (j - 1, j):  # up-parent, down-parent
                if 0 <= parent <= t - 1:
                    x_p, y_p = strat[t - 1][parent]
                    before = x_p * S[j] + y_p * B
                    assert before == pytest.approx(res["lattice"][t][j], abs=1e-9)


def test_put_on_futures_matches_course():
    m = BinomialModel.from_black_scholes(100, 0.02, 0.20, 0.5, 10, div_yield=0.01)
    assert price_option_on_futures(m, 100, "put")["price"] == pytest.approx(5.21, abs=0.005)


def test_binomial_converges_to_black_scholes():
    args = dict(S0=100, r=0.02, sigma=0.20, T=0.5, div_yield=0.01)
    bs = bs_call(100, 100, 0.02, 0.20, 0.5, 0.01)
    errs = []
    for n in (10, 100, 1000):
        m = BinomialModel.from_black_scholes(n=n, **args)
        errs.append(abs(price_option(m, 100, "call")["price"] - bs))
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 2e-3


def test_put_call_parity_black_scholes():
    S0, K, r, c, sigma, T = 100, 95, 0.03, 0.01, 0.25, 1.0
    lhs = bs_put(S0, K, r, sigma, T, c) + S0 * math.exp(-c * T)
    rhs = bs_call(S0, K, r, sigma, T, c) + K * math.exp(-r * T)
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_put_call_parity_binomial_european():
    m = BinomialModel.from_black_scholes(100, 0.03, 0.25, 1.0, 200, div_yield=0.01)
    K = 95
    call = price_option(m, K, "call")["price"]
    put = price_option(m, K, "put")["price"]
    # with the calibrated dividend, S0 e^{-cT} is the forward-adjusted spot
    assert put + 100 * math.exp(-0.01 * 1.0) == pytest.approx(call + K * math.exp(-0.03), abs=1e-9)


def test_implied_vol_roundtrip():
    price = bs_call(100, 110, 0.02, 0.37, 0.75, 0.0)
    assert implied_vol(price, "call", 100, 110, 0.02, 0.75) == pytest.approx(0.37, abs=1e-8)


def test_implied_vol_rejects_impossible_price():
    with pytest.raises(ValueError):
        implied_vol(0.0, "call", 100, 100, 0.02, 0.5)


def test_arbitrage_parameters_rejected():
    with pytest.raises(ValueError):
        BinomialModel(100, 1.07, 1.10, 3)  # R > u
    with pytest.raises(ValueError):
        BinomialModel(100, 1.07, 0.90, 3)  # R < d


def test_call_price_independent_of_real_world_probability():
    # q depends only on (u, d, R, c): nothing else enters the pricing formula.
    m = BinomialModel(**COURSE)
    assert 0 < m.q < 1
    assert m.q == pytest.approx((1.01 - 1 / 1.07) / (1.07 - 1 / 1.07))
