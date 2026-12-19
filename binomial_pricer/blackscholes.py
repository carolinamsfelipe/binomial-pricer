"""Black-Scholes formulas with a continuous dividend yield, and implied vol."""

from __future__ import annotations

import math


def _N(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _d1_d2(S0: float, K: float, r: float, c: float, sigma: float, T: float):
    d1 = (math.log(S0 / K) + (r - c + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def bs_call(S0: float, K: float, r: float, sigma: float, T: float, c: float = 0.0) -> float:
    d1, d2 = _d1_d2(S0, K, r, c, sigma, T)
    return S0 * math.exp(-c * T) * _N(d1) - K * math.exp(-r * T) * _N(d2)


def bs_put(S0: float, K: float, r: float, sigma: float, T: float, c: float = 0.0) -> float:
    """European put via put-call parity: P + S0 e^{-cT} = C + K e^{-rT}."""
    call = bs_call(S0, K, r, sigma, T, c)
    return call + K * math.exp(-r * T) - S0 * math.exp(-c * T)


def bs_price(kind: str, S0, K, r, sigma, T, c=0.0) -> float:
    return bs_call(S0, K, r, sigma, T, c) if kind == "call" else bs_put(S0, K, r, sigma, T, c)


def implied_vol(
    market_price: float,
    kind: str,
    S0: float,
    K: float,
    r: float,
    T: float,
    c: float = 0.0,
    lo: float = 1e-4,
    hi: float = 5.0,
    tol: float = 1e-10,
) -> float:
    """Implied volatility by bisection (price is increasing in sigma).

    Raises ValueError if the price is outside the no-arbitrage range spanned by
    [lo, hi], so a bad quote is reported instead of returning a wrong number.
    """
    f_lo = bs_price(kind, S0, K, r, lo, T, c) - market_price
    f_hi = bs_price(kind, S0, K, r, hi, T, c) - market_price
    if f_lo > 0 or f_hi < 0:
        raise ValueError(
            "market_price outside the range attainable with sigma in "
            f"[{lo}, {hi}] (no implied volatility)"
        )
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = bs_price(kind, S0, K, r, mid, T, c) - market_price
        if abs(f_mid) < tol:
            return mid
        if f_mid > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
