"""Potentials (negative log-densities) used throughout the project.

A *potential* V defines an unnormalised target density p(x) = exp(-V(x)).
All samplers in this package assume the potential has been *pre-adjusted*
(Chewi et al. 2022, and Chapter 3 of the thesis):

    V(0) = 0,   V'(0) = 0,   1 <= V''(x) <= kappa  for all x,

where kappa = beta / alpha is the condition number of the original
alpha-strongly-convex, beta-smooth potential.  `preprocess_potential`
performs this reduction for a general potential.

Every oracle query (an evaluation of V, V' or V'') is counted, because the
whole point of the thesis is *query complexity*: how many oracle calls an
algorithm needs to produce one sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class Oracle:
    """Wraps a potential and counts oracle queries.

    The oracle gives access to V (and optionally V', V'') at a point,
    which is exactly the "oracle information" of the thesis (Def. 2).
    """

    V: Callable[[float], float]
    Vp: Optional[Callable[[float], float]] = None
    Vpp: Optional[Callable[[float], float]] = None
    queries: int = field(default=0)

    def value(self, x: float) -> float:
        self.queries += 1
        return self.V(x)

    def grad(self, x: float) -> float:
        if self.Vp is None:
            raise ValueError("This oracle has no first-derivative information.")
        self.queries += 1
        return self.Vp(x)

    def reset(self) -> None:
        self.queries = 0


def standard_normal_potential() -> Oracle:
    """V(x) = x^2 / 2 -- the standard normal, kappa = 1 (trivial case)."""
    return Oracle(V=lambda x: 0.5 * x * x,
                  Vp=lambda x: x,
                  Vpp=lambda x: 1.0)


def preprocess_potential(V: Callable[[float], float],
                         alpha: float,
                         search_width: float = 50.0):
    """Reduce a general alpha-strongly-convex potential to canonical form.

    Step 0 of the thesis algorithm: find the mode m of exp(-V), then define

        V_tilde(x) = V(m + x / sqrt(alpha)) - V(m)

    so that V_tilde(0) = 0, V_tilde'(0) = 0 and 1 <= V_tilde'' <= kappa.
    A sample X_tilde from exp(-V_tilde) maps back through
        X = m + X_tilde / sqrt(alpha).

    Returns (V_tilde, to_original) where to_original maps canonical samples
    back to the original coordinates.
    """
    res = minimize_scalar(V, bounds=(-search_width, search_width),
                          method="bounded")
    mode = float(res.x)
    V_mode = float(res.fun)
    sqrt_a = np.sqrt(alpha)

    def V_tilde(x: float) -> float:
        return V(mode + x / sqrt_a) - V_mode

    def to_original(x: float) -> float:
        return mode + x / sqrt_a

    return V_tilde, to_original, mode


# ---------------------------------------------------------------------------
# Bayesian logistic regression toy example (thesis, Chapter 3.2)
# ---------------------------------------------------------------------------

#: The five-point dataset used in the thesis: x = 1..5, y as generated there.
LOGISTIC_X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
LOGISTIC_Y = np.array([0.0, 1.0, 0.0, 0.0, 1.0])


def logistic_posterior_potential(x: np.ndarray = LOGISTIC_X,
                                 y: np.ndarray = LOGISTIC_Y):
    """Potential of the posterior for 1-parameter logistic regression.

    Prior N(0, 1) on the slope b, Bernoulli likelihood with
    P(y=1 | x) = sigmoid(b * x).  The posterior potential is

        V(b) = b^2 / 2 - sum_i [ y_i log s(b x_i) + (1 - y_i) log(1 - s(b x_i)) ]

    Because the prior contributes V'' >= 1 and the likelihood contributes a
    bounded, positive curvature ( sum x_i^2 / 4 at most ), V satisfies
    1 <= V'' <= 1 + sum(x_i^2) / 4, i.e. the strong-log-concavity condition
    of the thesis with a *computable* kappa.
    """

    def V(b: float) -> float:
        z = b * x
        # log(1 + exp(z)) computed stably:
        log1pexp = np.logaddexp(0.0, z)
        loglik = np.sum(y * z - log1pexp)
        return 0.5 * b * b - loglik

    kappa_bound = 1.0 + float(np.sum(x * x)) / 4.0
    return V, kappa_bound
