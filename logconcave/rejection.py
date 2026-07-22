"""Query-efficient rejection sampling for 1-D strongly log-concave targets.

Python re-implementation (and completion) of the sampler of

    Chewi, Gerber, Lu, Le Gouic, Rigollet (COLT 2022):
    "The query complexity of sampling from strongly log-concave
     distributions in one dimension"

as implemented and extended in the accompanying MSc thesis (Chapter 3).

The algorithm, for a pre-adjusted potential V (V(0) = V'(0) = 0,
1 <= V'' <= kappa):

  Step 1.  Binary-search the index set {0, ..., ceil(log2(kappa)/2)} for the
           smallest i+ (resp. i-) with V(+2^i / sqrt(kappa)) >= 1/2
           (resp. V(-2^i / sqrt(kappa)) >= 1/2).  This costs
           O(log log kappa) oracle queries and yields the two "nail points"
           x- and x+.
  Step 2.  Build the upper envelope  q~ (Gaussian-type tails glued to a flat
           middle) and a *second* piecewise exponential-uniform-exponential
           proposal g >= q~ that admits exact inverse-CDF sampling.
           The two-layer construction is the thesis's contribution: Chewi et
           al. leave "sample from q~" unspecified, and q~ has no closed-form
           CDF; bounding q~ by g reduces it to one more rejection step that
           costs *zero* oracle queries.
  Step 3.  Rejection-sample q~ from g (no oracle queries).
  Step 4.  Rejection-sample the target p~ = exp(-V) from q~ (one oracle
           query per proposed point; O(1) expected rounds).

Total: O(log log kappa) queries per sample, matching the lower bound of
Chapter 2 up to constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .potentials import Oracle


@dataclass
class RejectionResult:
    sample: float
    total_queries: int
    bs_queries_minus: int
    bs_queries_plus: int
    rejection_queries: int
    rejection_rounds: int


# ---------------------------------------------------------------------------
# Step 1: nail points by binary search
# ---------------------------------------------------------------------------

def _binary_search_nail(oracle: Oracle, kappa: float, sign: int):
    """Smallest i in {0..ceil(log2(kappa)/2)} with V(sign * 2^i / sqrt(k)) >= 1/2.

    Returns (index, queries).  For kappa = 1 the index set is {0} and the
    search is free -- the thesis's "trivial case".
    """
    lo, hi = 0, int(np.ceil(0.5 * np.log2(kappa)))
    queries = 0
    while lo < hi:
        mid = (lo + hi) // 2
        queries += 1
        if oracle.value(sign * (2.0 ** mid) / np.sqrt(kappa)) >= 0.5:
            hi = mid
        else:
            lo = mid + 1
    return lo, queries


# ---------------------------------------------------------------------------
# Steps 2-4: envelope, proposal, two-layer rejection
# ---------------------------------------------------------------------------

def envelope(x: np.ndarray | float, xm: float, xp: float):
    """Upper envelope q~ of the target (thesis eq. for q~).  Vectorised."""
    x = np.asarray(x, dtype=float)
    left = np.exp(-(x - xm) / (2.0 * xm) - 0.5 * (x - xm) ** 2)
    right = np.exp(-(x - xp) / (2.0 * xp) - 0.5 * (x - xp) ** 2)
    return np.where(x <= xm, left, np.where(x >= xp, right, 1.0))


def proposal(x: np.ndarray | float, xm: float, xp: float):
    """Piecewise exponential-uniform-exponential upper bound g of q~."""
    x = np.asarray(x, dtype=float)
    left = np.exp(-(x - xm) / (2.0 * xm))
    right = np.exp(-(x - xp) / (2.0 * xp))
    return np.where(x < xm, left, np.where(x > xp, right, 1.0))


def _proposal_masses(xm: float, xp: float):
    """Normalising masses of g: left exp tail, uniform middle, right exp tail."""
    t = 3.0 * xp - 3.0 * xm            # = (-2 xm) + (xp - xm) + (2 xp)
    p_left = (-2.0 * xm) / t
    p_mid = (xp - xm) / t
    p_right = (2.0 * xp) / t
    return p_left, p_mid, p_right, t


def _sample_proposal(rng: np.random.Generator, xm: float, xp: float) -> float:
    """Exact inverse-CDF sample from the normalised proposal g."""
    p_left, p_mid, _, _ = _proposal_masses(xm, xp)
    u = rng.uniform()
    if u <= p_left:
        # left tail: x = xm - 2|xm| * E,  E ~ Exp(1)
        return xm + 2.0 * xm * (-np.log(1.0 - u / p_left))
    if u <= p_left + p_mid:
        return xm + (xp - xm) * (u - p_left) / p_mid
    # right tail: x = xp + 2 xp * E
    return xp + 2.0 * xp * (-np.log(1.0 - (u - p_left - p_mid) / (1.0 - p_left - p_mid)))


def _sample_envelope(rng: np.random.Generator, xm: float, xp: float) -> float:
    """Step 3: rejection-sample q~ using g.  Costs no oracle queries."""
    while True:
        x = _sample_proposal(rng, xm, xp)
        if rng.uniform() < envelope(x, xm, xp) / proposal(x, xm, xp):
            return float(x)


def sample_one(oracle: Oracle, kappa: float,
               rng: np.random.Generator) -> RejectionResult:
    """Draw one exact sample from p ~ exp(-V); count every oracle query."""
    start = oracle.queries
    i_minus, q_minus = _binary_search_nail(oracle, kappa, sign=-1)
    i_plus, q_plus = _binary_search_nail(oracle, kappa, sign=+1)
    xm = -(2.0 ** i_minus) / np.sqrt(kappa)
    xp = +(2.0 ** i_plus) / np.sqrt(kappa)

    rounds = 0
    while True:
        rounds += 1
        x = _sample_envelope(rng, xm, xp)
        # one oracle query for the accept test:
        if rng.uniform() < np.exp(-oracle.value(x)) / envelope(x, xm, xp):
            break

    total = oracle.queries - start
    return RejectionResult(sample=x,
                           total_queries=total,
                           bs_queries_minus=q_minus,
                           bs_queries_plus=q_plus,
                           rejection_queries=rounds,
                           rejection_rounds=rounds)


def sample(oracle: Oracle, kappa: float, n: int,
           rng: np.random.Generator | None = None):
    """Draw n i.i.d. samples; returns (samples, per-sample query counts)."""
    rng = rng or np.random.default_rng()
    xs = np.empty(n)
    queries = np.empty(n, dtype=int)
    for i in range(n):
        res = sample_one(oracle, kappa, rng)
        xs[i] = res.sample
        queries[i] = res.total_queries
    return xs, queries


# ---------------------------------------------------------------------------
# Baseline: naive rejection sampling from a wide Gaussian proposal
# ---------------------------------------------------------------------------

def naive_rejection(oracle: Oracle, n: int, proposal_sd: float = 3.0,
                    M: float | None = None,
                    rng: np.random.Generator | None = None):
    """Textbook rejection sampler used as a query-cost baseline.

    Proposal N(0, proposal_sd^2) with constant M chosen (generously) so that
    exp(-V(x)) <= M * phi(x).  Every accept test costs one oracle query, and
    the acceptance rate does not improve with structure knowledge -- this is
    what the binary-search construction buys us.
    """
    rng = rng or np.random.default_rng()
    if M is None:
        M = proposal_sd * np.sqrt(2.0 * np.pi) * 1.5
    out = np.empty(n)
    start = oracle.queries
    got = 0
    while got < n:
        x = rng.normal(0.0, proposal_sd)
        phi = np.exp(-0.5 * (x / proposal_sd) ** 2) / (proposal_sd * np.sqrt(2 * np.pi))
        if rng.uniform() < np.exp(-oracle.value(x)) / (M * phi):
            out[got] = x
            got += 1
    return out, oracle.queries - start
