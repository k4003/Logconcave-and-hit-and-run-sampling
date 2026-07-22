"""Correctness tests: every sampler is checked against the law it claims."""

import numpy as np
import pytest
from scipy import stats

from logconcave import (Oracle, standard_normal_potential, sample,
                        naive_rejection, envelope, proposal,
                        preprocess_potential, logistic_posterior_potential,
                        hit_and_run, lower_bound)


RNG = np.random.default_rng(5543959)


def test_envelope_dominates_target_and_proposal_dominates_envelope():
    xm, xp = -1.0, 1.0
    xs = np.linspace(-8, 8, 4001)
    q = envelope(xs, xm, xp)
    g = proposal(xs, xm, xp)
    p = np.exp(-0.5 * xs ** 2)          # standard normal, kappa = 1
    assert np.all(q >= p - 1e-12), "envelope must upper-bound the target"
    assert np.all(g >= q - 1e-12), "proposal must upper-bound the envelope"


def test_rejection_sampler_matches_standard_normal():
    oracle = standard_normal_potential()
    xs, queries = sample(oracle, kappa=1.0, n=4000, rng=RNG)
    ks = stats.kstest(xs, "norm")
    assert ks.pvalue > 0.01, f"KS test failed: {ks}"
    # kappa = 1: binary search is free, so queries = rejection rounds only
    assert queries.min() >= 1
    # thesis reports ~1.5 queries/sample for the standard normal
    assert 1.2 < queries.mean() < 2.0


def test_query_complexity_is_loglog_in_kappa():
    """Binary-search cost grows like log log kappa: tiny even for huge kappa."""
    means = []
    for kappa in (1.0, 10.0, 1e4):
        oracle = standard_normal_potential()   # V''=1 satisfies any bound >= 1
        xs, queries = sample(oracle, kappa=kappa, n=300, rng=RNG)
        means.append(queries.mean())
    assert means[0] < means[2] < means[0] + 12, means


def test_naive_baseline_needs_more_queries():
    oracle = standard_normal_potential()
    xs, q_naive = naive_rejection(oracle, n=500, rng=RNG)
    oracle2 = standard_normal_potential()
    _, q_smart = sample(oracle2, kappa=1.0, n=500, rng=RNG)
    ks = stats.kstest(xs, "norm")
    assert ks.pvalue > 0.01
    assert q_naive > q_smart.sum(), "structured sampler should be cheaper"


def test_logistic_posterior_sampling():
    V, kappa = logistic_posterior_potential()
    Vt, back, mode = preprocess_potential(V, alpha=1.0)
    oracle = Oracle(V=Vt)
    xs, _ = sample(oracle, kappa=kappa, n=3000, rng=RNG)
    betas = np.array([back(x) for x in xs])
    # cross-check against a long importance-weighted grid integration
    grid = np.linspace(-4, 5, 20001)
    w = np.exp(-np.array([V(g) for g in grid]))
    w /= w.sum()
    mean_ref = float(grid @ w)
    var_ref = float(((grid - mean_ref) ** 2) @ w)
    assert abs(betas.mean() - mean_ref) < 0.1
    assert abs(betas.var() - var_ref) < 0.15
    # NB: the thesis quotes a *sample* mean of 0.7242 and itself flags it as
    # "seriously distorted"; the exact posterior mean for this dataset is
    # ~ -0.04 (the 5 labels were generated with slope 0.0008, i.e. noise).


def test_hit_and_run_2d_normal():
    V = lambda x: 0.5 * float(x @ x)
    g = lambda x: x
    res = hit_and_run(V, g, x0=np.zeros(2), n_steps=6000, kappa=1.0, rng=RNG)
    xs = res.samples[500:]              # burn-in
    for dim in range(2):
        ks = stats.kstest(xs[::5, dim], "norm")
        assert ks.pvalue > 0.005, f"dim {dim}: {ks}"
    assert res.total_queries > 0


def test_hit_and_run_unit_disc():
    V = lambda x: 0.5 * float(x @ x)
    g = lambda x: x
    res = hit_and_run(V, g, x0=np.zeros(2), n_steps=3000, kappa=1.0,
                      support_radius=1.0, rng=RNG)
    r = np.linalg.norm(res.samples, axis=1)
    assert np.all(r <= 1.0 + 1e-9), "samples must stay inside the disc"
    assert r.max() > 0.9, "chain should explore up to the boundary"


def test_lower_bound_is_vacuous_for_practical_kappa():
    ks = np.array([2.0, 1e3, 1e12])
    assert np.all(lower_bound(ks) < 1.0)
