"""Experiment 1 -- the 1-D sampler on the standard normal (thesis §3.2).

Produces:
  figures/fig1_envelopes.png     envelope / proposal / target geometry
  figures/fig2_normal_hist.png   10k samples vs the N(0,1) density
  figures/fig3_kappa_scaling.png query cost as the assumed kappa grows
and prints the query-count breakdown that reproduces the thesis numbers
(~1.5 oracle queries per sample at kappa = 1; binary search cost 0).
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from logconcave import (standard_normal_potential, sample, sample_one,
                        naive_rejection, envelope, proposal)

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(5543959)

# --- Fig 1: the two-layer geometry -----------------------------------------
xm, xp = -1.0, 1.0
xs = np.linspace(-4, 4, 1000)
plt.figure(figsize=(7, 4))
plt.plot(xs, np.exp(-0.5 * xs ** 2), label=r"target  $\tilde p = e^{-V}$")
plt.plot(xs, envelope(xs, xm, xp), label=r"envelope  $\tilde q$")
plt.plot(xs, proposal(xs, xm, xp), label=r"proposal  $g$")
plt.axvline(xm, ls=":", c="grey"); plt.axvline(xp, ls=":", c="grey")
plt.text(xm, 1.05, r"$x_-$", ha="center"); plt.text(xp, 1.05, r"$x_+$", ha="center")
plt.legend(); plt.title("Two-layer rejection construction (standard normal)")
plt.tight_layout(); plt.savefig(FIG / "fig1_envelopes.png", dpi=150); plt.close()

# --- Fig 2: sampling quality + query breakdown -----------------------------
oracle = standard_normal_potential()
N = 10_000
res = [sample_one(oracle, kappa=1.0, rng=rng) for _ in range(N)]
draws = np.array([r.sample for r in res])
total_q = sum(r.total_queries for r in res)
bs_q = sum(r.bs_queries_minus + r.bs_queries_plus for r in res)
rej_q = sum(r.rejection_queries for r in res)

print(f"[normal, kappa=1]  samples={N}")
print(f"  overall query complexity : {total_q}")
print(f"  binary-search queries    : {bs_q}   (log2(1)=0 -> search is free)")
print(f"  rejection-step queries   : {rej_q}  ({rej_q/N:.3f} per sample)")
ks = stats.kstest(draws, "norm")
print(f"  KS vs N(0,1): D={ks.statistic:.4f}, p={ks.pvalue:.3f}")

plt.figure(figsize=(7, 4))
plt.hist(draws, bins=60, density=True, alpha=0.6, label=f"{N} samples")
plt.plot(xs, stats.norm.pdf(xs), lw=2, label="N(0,1) density")
plt.legend(); plt.title(f"Query-efficient rejection sampling "
                        f"({total_q/N:.2f} oracle queries / sample)")
plt.tight_layout(); plt.savefig(FIG / "fig2_normal_hist.png", dpi=150); plt.close()

# --- baseline comparison ---------------------------------------------------
oracle_b = standard_normal_potential()
_, naive_q = naive_rejection(oracle_b, n=N, rng=rng)
print(f"  naive rejection baseline : {naive_q} queries "
      f"({naive_q/N:.2f} per sample)")

# --- Fig 3: dependence on the assumed condition number ---------------------
kappas = np.unique(np.round(np.geomspace(1, 200, 25)).astype(int))
mean_q, bs_part = [], []
for k in kappas:
    orc = standard_normal_potential()      # V'' = 1 <= k: valid for any k
    rs = [sample_one(orc, kappa=float(k), rng=rng) for _ in range(400)]
    mean_q.append(np.mean([r.total_queries for r in rs]))
    bs_part.append(np.mean([r.bs_queries_minus + r.bs_queries_plus for r in rs]))

plt.figure(figsize=(7, 4))
plt.plot(kappas, mean_q, "o-", label="total queries / sample")
plt.plot(kappas, bs_part, "s-", label="binary-search part")
plt.xscale("log")
plt.xlabel(r"assumed condition number $\kappa$")
plt.ylabel("oracle queries per sample")
plt.title(r"Query cost grows like $\log\log\kappa$ (thesis §3.2)")
plt.legend(); plt.tight_layout()
plt.savefig(FIG / "fig3_kappa_scaling.png", dpi=150); plt.close()
print(f"  kappa sweep: mean queries ranged "
      f"{min(mean_q):.2f} -> {max(mean_q):.2f} for kappa 1 -> 200")
