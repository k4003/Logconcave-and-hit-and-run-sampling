"""Experiment 2 -- Bayesian logistic regression posterior (thesis §3.2).

The practical use-case: any log-likelihood with bounded curvature plus a
Gaussian prior gives a posterior satisfying 1 <= V'' <= kappa with a
*computable* kappa (here 1 + sum(x_i^2)/4 = 14.75), so the sampler applies.

Also reproduces the thesis's "drift" phenomenon: if Step 0 (recentering the
potential at its mode) is skipped, the envelope is built around the wrong
point and the histogram drifts away from the true posterior.

Produces figures/fig4_logistic.png and prints summary statistics.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from logconcave import (Oracle, logistic_posterior_potential,
                        preprocess_potential, sample)

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(5543959)

V, kappa = logistic_posterior_potential()
print(f"[logistic posterior]  computable kappa bound = {kappa:.2f}")

# reference density by dense numerical integration
grid = np.linspace(-3.5, 3.5, 4001)
dens = np.exp(-np.array([V(g) for g in grid]))
Z = np.trapezoid(dens, grid)
dens /= Z
mean_ref = np.trapezoid(grid * dens, grid)
print(f"  exact posterior mean = {mean_ref:.4f} "
      f"(thesis sample mean 0.7242 is flagged there as distorted)")

# --- correct pipeline: Step 0 + sampler ------------------------------------
Vt, back, mode = preprocess_potential(V, alpha=1.0)
oracle = Oracle(V=Vt)
N = 8000
xs, queries = sample(oracle, kappa=kappa, n=N, rng=rng)
betas = np.array([back(x) for x in xs])
print(f"  mode found at {mode:.4f}; {N} samples, "
      f"{queries.mean():.2f} queries/sample")
print(f"  sample mean = {betas.mean():.4f}  (reference {mean_ref:.4f})")

# --- broken pipeline: skip the mode shift ----------------------------------
# The envelope is always built around 0; feed it a target whose mode is at
# 0.8 (N(0.8,1)) *without* recentering and the histogram drifts -- the same
# phenomenon the thesis shows with an under-estimated kappa-hat.
V_off = lambda x: 0.5 * (x - 0.8) ** 2
xs_drift, _ = sample(Oracle(V=V_off), kappa=1.0, n=N, rng=rng)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(betas, bins=50, density=True, alpha=0.6, label="samples")
axes[0].plot(grid, dens, lw=2, label="posterior (numeric)")
axes[0].set_title(f"With Step 0: mean {betas.mean():.3f} vs {mean_ref:.3f}")
axes[0].legend()

g2 = np.linspace(-3, 4, 800)
axes[1].hist(xs_drift, bins=50, density=True, alpha=0.6, label="samples")
axes[1].plot(g2, np.exp(-0.5 * (g2 - 0.8) ** 2) / np.sqrt(2 * np.pi),
             lw=2, label="true density N(0.8, 1)")
axes[1].set_title("Step 0 skipped: envelope centred at 0 $\\Rightarrow$ drift")
axes[1].legend()
plt.tight_layout(); plt.savefig(FIG / "fig4_logistic.png", dpi=150); plt.close()
print(f"  drift demo: sample mean without recentering = {xs_drift.mean():.3f} "
      f"(true mean 0.8)")
