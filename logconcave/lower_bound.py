"""The explicit query-complexity lower bound of the thesis (Chapter 2).

Chewi et al. prove that any algorithm outputting a sample within total
variation 1/64 of a kappa-conditioned strongly log-concave target must make

    n  >=  Omega(log log kappa)

oracle queries.  The thesis re-derives the bound keeping all constants
explicit.  The construction:

  1. Build a family {p_1, ..., p_m} of potentials whose curvature V''
     oscillates between 1 and kappa on dyadic intervals, with
     m = floor( (log2(2 kappa ln 2) + 2) / 2 ).  Members are pairwise
     >= 1/32 apart on witness intervals, so sampling well implies
     *identifying* the index.
  2. A sampler making n queries induces a Markov chain
     Z -> {x_j, O_Z(x_j)} -> Z_hat.  Each oracle answer takes at most 5
     distinct values as Z varies (the key combinatorial lemma), so the
     mutual information is at most n log 5.
  3. Fano's inequality then forces  1/64 <= (n log 5 + 1) / log m.

Rearranged, the explicit bound is

    n >= ( log(m) / 64 - 1 ) / log 5.

The thesis's observation (reproduced by `plot` below): with these constants
the bound is *vacuous* (< 1) until kappa is astronomically large -- an
honest caveat about asymptotic lower bounds, and the reason the thesis
focuses on the constructive upper bound instead.  It also notes the bound
survives for exact samplers with 1/32 in place of 1/64.
"""

from __future__ import annotations

import numpy as np


def family_size(kappa: np.ndarray | float) -> np.ndarray:
    """m(kappa): number of distinguishable members in the hard family."""
    kappa = np.asarray(kappa, dtype=float)
    return np.floor(0.5 * (np.log2(2.0 * kappa * np.log(2.0)) + 2.0))


def lower_bound(kappa: np.ndarray | float) -> np.ndarray:
    """Explicit lower bound n(kappa) on the number of oracle queries."""
    m = family_size(kappa)
    return (np.log(m) / 64.0 - 1.0) / np.log(5.0)


def kappa_where_nontrivial() -> float:
    """Smallest kappa (roughly) where the explicit bound exceeds 1.

    Solves (log m)/64 - 1 > log 5  =>  m > exp(64 (1 + log 5)),
    then inverts m(kappa).  Returned as log10(kappa) because the number
    itself overflows double precision -- which is precisely the thesis's
    point about the bound being practically vacuous.
    """
    log_m = 64.0 * (1.0 + np.log(5.0))
    # m ~ log2(kappa)/2  =>  kappa ~ 2^(2m)
    log10_kappa = 2.0 * np.exp(log_m) * np.log10(2.0)
    return log10_kappa
