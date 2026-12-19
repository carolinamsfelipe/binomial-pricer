"""Multi-period binomial model: European/American options, replicating
strategies and options on futures.

Conventions (as in Columbia's FE&RM course, Haugh & Iyengar):
- ``R``  gross risk-free rate per period (cash account grows by R each period).
- ``c``  proportional dividend per period (c * S_i is paid at t = i + 1).
- ``u``  up factor, ``d = 1/u`` down factor.
- No arbitrage requires  d + c < R < u + c.
- Risk-neutral probability  q = (R - d - c) / (u - d).
- Price = discounted risk-neutral expectation, working backwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BinomialModel:
    """One-period factors repeated over ``n`` periods."""

    S0: float
    u: float
    R: float
    n: int
    c: float = 0.0  # proportional dividend per period

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be >= 1")
        if self.u <= 1:
            raise ValueError("u must be > 1 (d = 1/u < 1)")
        d = 1.0 / self.u
        if not (d + self.c < self.R < self.u + self.c):
            raise ValueError(
                f"Arbitrage: need d + c < R < u + c, got d={d:.4f}, "
                f"c={self.c:.4f}, R={self.R:.4f}, u={self.u:.4f}"
            )

    @property
    def d(self) -> float:
        return 1.0 / self.u

    @property
    def q(self) -> float:
        """Risk-neutral probability of an up move."""
        return (self.R - self.d - self.c) / (self.u - self.d)

    # ------------------------------------------------------------------ #
    # Lattices (arrays of length t+1 at each time t, index j = # up moves)
    # ------------------------------------------------------------------ #
    def stock_nodes(self, t: int) -> np.ndarray:
        j = np.arange(t + 1)
        return self.S0 * self.u ** j * self.d ** (t - j)

    def stock_lattice(self) -> list[np.ndarray]:
        return [self.stock_nodes(t) for t in range(self.n + 1)]

    # ------------------------------------------------------------------ #
    # Calibration from Black-Scholes parameters
    # ------------------------------------------------------------------ #
    @classmethod
    def from_black_scholes(
        cls, S0: float, r: float, sigma: float, T: float, n: int, div_yield: float = 0.0
    ) -> "BinomialModel":
        """Calibrate with u = exp(sigma*sqrt(T/n)), R = exp(r*T/n) and the
        per-period dividend c_n chosen so that R - c = exp((r - div_yield) T/n)."""
        dt = T / n
        R = math.exp(r * dt)
        c = R - math.exp((r - div_yield) * dt)
        return cls(S0=S0, u=math.exp(sigma * math.sqrt(dt)), R=R, n=n, c=c)


def _payoff(S: np.ndarray, K: float, kind: str) -> np.ndarray:
    if kind == "call":
        return np.maximum(S - K, 0.0)
    if kind == "put":
        return np.maximum(K - S, 0.0)
    raise ValueError("kind must be 'call' or 'put'")


def price_option(
    m: BinomialModel, K: float, kind: str = "call", style: str = "european"
) -> dict:
    """Price an option by backward induction.

    Returns a dict with ``price``, the option value ``lattice`` and, for
    American options, a boolean ``exercise`` lattice marking the nodes where
    early exercise is optimal.
    """
    if style not in ("european", "american"):
        raise ValueError("style must be 'european' or 'american'")
    q, R = m.q, m.R

    values = [None] * (m.n + 1)
    exercise = [np.zeros(t + 1, dtype=bool) for t in range(m.n + 1)]
    values[m.n] = _payoff(m.stock_nodes(m.n), K, kind)

    for t in range(m.n - 1, -1, -1):
        cont = (q * values[t + 1][1:] + (1 - q) * values[t + 1][:-1]) / R
        if style == "american":
            ex = _payoff(m.stock_nodes(t), K, kind)
            exercise[t] = ex > cont + 1e-12
            cont = np.maximum(cont, ex)
        values[t] = cont

    return {"price": float(values[0][0]), "lattice": values, "exercise": exercise}


def replicating_strategy(m: BinomialModel, option_lattice: list[np.ndarray]) -> list[np.ndarray]:
    """Self-financing replicating strategy (x, y) at every non-terminal node.

    x = shares held, y = units of the cash account (B_t = R**t, B_0 = 1), the
    convention of the course slides: the value of the portfolio at node (t, j)
    is  x * S + y * B_t.  Solves, at each node,
        x (u + c) S + y B_{t+1} = C_up
        x (d + c) S + y B_{t+1} = C_down
    Returns a list (one entry per t = 0..n-1) of arrays of shape (t+1, 2).
    """
    out = []
    for t in range(m.n):
        S = m.stock_nodes(t)
        Cu, Cd = option_lattice[t + 1][1:], option_lattice[t + 1][:-1]
        x = (Cu - Cd) / ((m.u - m.d) * S)
        y = (Cu - x * (m.u + m.c) * S) / m.R ** (t + 1)
        out.append(np.column_stack([x, y]))
    return out


def futures_lattice(m: BinomialModel) -> list[np.ndarray]:
    """Futures price lattice: F_n = S_n and F_t = E^Q[F_{t+1}]."""
    F = [None] * (m.n + 1)
    F[m.n] = m.stock_nodes(m.n)
    for t in range(m.n - 1, -1, -1):
        F[t] = m.q * F[t + 1][1:] + (1 - m.q) * F[t + 1][:-1]
    return F


def price_option_on_futures(
    m: BinomialModel, K: float, kind: str = "put", style: str = "european"
) -> dict:
    """Option on a futures contract with the same expiry as the option.

    The underlying of the option is the futures price F_t (a Q-martingale).
    """
    F = futures_lattice(m)
    q, R = m.q, m.R
    values = [None] * (m.n + 1)
    values[m.n] = _payoff(F[m.n], K, kind)
    for t in range(m.n - 1, -1, -1):
        cont = (q * values[t + 1][1:] + (1 - q) * values[t + 1][:-1]) / R
        if style == "american":
            cont = np.maximum(cont, _payoff(F[t], K, kind))
        values[t] = cont
    return {"price": float(values[0][0]), "lattice": values, "futures": F}
