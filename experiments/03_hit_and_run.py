"""Experiment 3 -- hit-and-run in 2-D (thesis Chapter 4).

(a) standard normal on R^2;  (b) normal restricted to the unit disc
(infinite potential outside the ball).  Produces figures/fig5_hitandrun.png
and prints oracle-query statistics and marginal KS tests.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from logconcave import hit_and_run

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(5543959)

V = lambda x: 0.5 * float(x @ x)
grad = lambda x: x

# (a) full plane -------------------------------------------------------------
res = hit_and_run(V, grad, x0=np.zeros(2), n_steps=8000, kappa=1.0, rng=rng)
chain = res.samples[500:]
print(f"[hit-and-run, N(0,I_2)]  steps=8000, "
      f"oracle queries total={res.total_queries} "
      f"({res.total_queries/8000:.2f} per step)")
for d in range(2):
    ks = stats.kstest(chain[::5, d], "norm")
    print(f"  marginal {d}: KS D={ks.statistic:.4f} p={ks.pvalue:.3f}")

# (b) unit disc --------------------------------------------------------------
res_disc = hit_and_run(V, grad, x0=np.zeros(2), n_steps=6000, kappa=1.0,
                       support_radius=1.0, rng=rng)
disc = res_disc.samples[500:]
print(f"[hit-and-run, disc]  max |x| = {np.linalg.norm(disc, axis=1).max():.4f} "
      f"(must be <= 1)")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
axes[0].plot(chain[::4, 0], chain[::4, 1], ".", ms=2, alpha=0.35)
axes[0].set_title("Hit-and-run samples, $N(0, I_2)$")
axes[0].set_aspect("equal")

axes[1].hist(chain[::2, 0], bins=50, density=True, alpha=0.6,
             label="marginal $x_1$")
g = np.linspace(-4, 4, 400)
axes[1].plot(g, stats.norm.pdf(g), lw=2, label="N(0,1)")
axes[1].legend(); axes[1].set_title("Marginal vs true density")

theta = np.linspace(0, 2 * np.pi, 200)
axes[2].plot(np.cos(theta), np.sin(theta), "k--", lw=1)
axes[2].plot(disc[::3, 0], disc[::3, 1], ".", ms=2, alpha=0.35)
axes[2].set_title("Gaussian restricted to the unit disc")
axes[2].set_aspect("equal")
plt.tight_layout(); plt.savefig(FIG / "fig5_hitandrun.png", dpi=150); plt.close()
