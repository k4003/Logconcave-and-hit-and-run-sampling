"""Hit-and-run with the query-efficient 1-D sampler along each line.

Chapter 4 of the thesis: the 1-D rejection sampler is only useful if it can
be lifted to several dimensions.  Hit-and-run (Lovasz 1999) does exactly
that: from the current point, draw a uniform random direction u, then draw
the next point from the *1-D restriction* of the target density along the
line { x + s u }.  That restriction of a strongly log-concave density is
again strongly log-concave, so each line step can be served by the same
envelope construction as in Chapter 3 -- with a line-adapted envelope
because the line's mode is generally not at the origin.

Per iteration:

  1. u ~ Uniform(S^{d-1}); project to the line's potential minimiser x*
     (for V = ||x||^2/2 this is the foot of the perpendicular from 0).
  2. Localise the 1-D minimiser inside [a, b] by bisection on the
     directional derivative (bsextreme in the R code) -- O(log) queries.
  3. Dyadic binary search for offsets 2^i / sqrt(kappa) at which the line
     potential first exceeds the level 3 -> points xa < a, xb > b.
     This mirrors the nail-point search of the 1-D algorithm.
  4. Two-layer rejection sampling along the line with envelope
        q~(s) = 1                                        on [xa, xb]
        q~(s) = exp(-3 - 3 (s-xb)/(xb-a) - (s-xb)^2/2)   for s > xb
        q~(s) = exp(-3 - 3 (s-xa)/(xa-b) - (s-xa)^2/2)   for s < xa
     and an exponential-uniform-exponential proposal above it.
  5. Move to x* + s u.  The chain is a Markov chain whose stationary law
     is the target.

Supports the two experiments of the thesis: the (correlated) Gaussian on
R^2 and the Gaussian restricted to the unit disc (a distribution with
*infinite* potential outside the ball, handled by rejecting such moves).

Note: two small defects of the original R implementation are fixed here and
flagged in the code: (i) the left/right tail masses of the proposal were
swapped, (ii) the expansion search tested Vm(b + 2^i)/sqrt(kappa) < 3
instead of Vm(b + 2^i/sqrt(kappa)) < 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class HitAndRunResult:
    samples: np.ndarray          # (n, d) chain states
    total_queries: int           # oracle queries across the whole run
    per_step_queries: np.ndarray  # (n,) query count of each step


def _bisect_minimiser(Wp: Callable[[float], float], a: float, b: float,
                      width_sq: float, counter: list) -> tuple[float, float]:
    """Shrink [a, b] around the line minimiser using the sign of W'."""
    if (b - a) ** 2 <= width_sq:
        return a, b
    wa = Wp(a); wb = Wp(b); counter[0] += 2
    if not (wa < 0.0 < wb):        # minimiser sits at an end already
        m = a if abs(wa) < abs(wb) else b
        h = 0.5 * np.sqrt(width_sq)
        return m - h, m + h
    while (b - a) ** 2 > width_sq:
        m = 0.5 * (a + b)
        wm = Wp(m); counter[0] += 1
        if wm < 0.0:
            a = m
        elif wm > 0.0:
            b = m
        else:
            h = 0.5 * np.sqrt(width_sq)
            return m - h, m + h
    return a, b


def _dyadic_level_search(W: Callable[[float], float], anchor: float,
                         sign: float, kappa: float, counter: list) -> float:
    """Smallest i with W(anchor + sign * 2^i / sqrt(kappa)) >= 3 (binary search)."""
    lo, hi = 0, int(np.ceil(0.5 * (3.0 + np.log2(max(kappa, 1.0)))) )
    while lo < hi:
        mid = (lo + hi) // 2
        counter[0] += 1
        if W(anchor + sign * (2.0 ** mid) / np.sqrt(kappa)) >= 3.0:
            hi = mid
        else:
            lo = mid + 1
    return anchor + sign * (2.0 ** lo) / np.sqrt(kappa)


def _line_envelope(s, xa, xb, a, b):
    s = np.asarray(s, dtype=float)
    right = np.exp(-3.0 - 3.0 * (s - xb) / (xb - a) - 0.5 * (s - xb) ** 2)
    left = np.exp(-3.0 - 3.0 * (s - xa) / (xa - b) - 0.5 * (s - xa) ** 2)
    return np.where((s >= xa) & (s <= xb), 1.0, np.where(s > xb, right, left))


def _line_proposal(s, xa, xb, a, b):
    s = np.asarray(s, dtype=float)
    right = np.exp(-3.0 * (s - xb) / (xb - a))
    left = np.exp(-3.0 * (s - xa) / (xa - b))
    return np.where((s >= xa) & (s <= xb), 1.0, np.where(s > xb, right, left))


def _sample_line_proposal(rng, xa, xb, a, b) -> float:
    mass_left = (b - xa) / 3.0     # fixed: was assigned to the right tail in R
    mass_mid = xb - xa
    mass_right = (xb - a) / 3.0
    t = mass_left + mass_mid + mass_right
    u = rng.uniform()
    if u <= mass_left / t:
        e = -np.log(1.0 - u * t / mass_left)
        return xa - (b - xa) / 3.0 * e
    if u <= (mass_left + mass_mid) / t:
        return xa + (u * t - mass_left) / mass_mid * (xb - xa)
    e = -np.log(1.0 - (u * t - mass_left - mass_mid) / mass_right)
    return xb + (xb - a) / 3.0 * e


def hit_and_run(V: Callable[[np.ndarray], float],
                grad_V: Callable[[np.ndarray], np.ndarray],
                x0: np.ndarray,
                n_steps: int,
                kappa: float = 1.0,
                support_radius: Optional[float] = None,
                rng: np.random.Generator | None = None) -> HitAndRunResult:
    """Run the hit-and-run chain for a strongly log-concave target exp(-V).

    Parameters
    ----------
    V, grad_V : the potential and its gradient on R^d (oracle information).
    x0        : starting point.
    n_steps   : chain length.
    kappa     : condition number bound used by the dyadic searches.
    support_radius : if given, the target is restricted to the closed ball
        of this radius (V = +inf outside) -- the thesis's unit-disc example.
    """
    rng = rng or np.random.default_rng()
    d = len(x0)
    pos = np.asarray(x0, dtype=float).copy()
    out = np.empty((n_steps, d))
    step_queries = np.empty(n_steps, dtype=int)
    total = 0

    for it in range(n_steps):
        counter = [0]
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)

        # closest point of the line to the potential's global mode (origin
        # for the thesis targets); serves as the line's parameter origin.
        t_star = -float(pos @ u)
        x_star = pos + t_star * u

        def point(s: float) -> np.ndarray:
            return x_star + s * u

        def W(s: float) -> float:
            p = point(s)
            if support_radius is not None and p @ p > support_radius ** 2:
                return np.inf
            return V(p) - V(x_star)

        def Wp(s: float) -> float:
            return float(grad_V(point(s)) @ u)

        # ----- localise the line minimiser -----------------------------
        r = float(np.linalg.norm(x_star))
        half = 2.0 * kappa * r
        width_sq = 2.0 / max(kappa, 1.0)
        if half == 0.0:
            a, b = -0.5 * np.sqrt(width_sq), 0.5 * np.sqrt(width_sq)
        else:
            a, b = _bisect_minimiser(Wp, -half, half, width_sq, counter)

        # ----- dyadic expansion to the level-3 points ------------------
        xb = _dyadic_level_search(W, b, +1.0, kappa, counter)
        xa = _dyadic_level_search(W, a, -1.0, kappa, counter)

        # ----- two-layer rejection sampling along the line -------------
        while True:
            while True:
                s = _sample_line_proposal(rng, xa, xb, a, b)
                if rng.uniform() < _line_envelope(s, xa, xb, a, b) / _line_proposal(s, xa, xb, a, b):
                    break
            counter[0] += 1                      # oracle query for W(s)
            w = W(s)
            target = 0.0 if np.isinf(w) else np.exp(-w)
            if rng.uniform() < target / _line_envelope(s, xa, xb, a, b):
                break

        pos = point(s)
        out[it] = pos
        step_queries[it] = counter[0]
        total += counter[0]

    return HitAndRunResult(samples=out, total_queries=total,
                           per_step_queries=step_queries)
