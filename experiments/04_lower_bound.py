"""Experiment 4 -- the explicit lower bound curve (thesis Chapter 2).

Plots n(kappa) = (log m(kappa)/64 - 1)/log 5 and shows the thesis's point:
with explicit constants the Omega(log log kappa) bound stays below zero for
every practically reachable kappa.  Produces figures/fig6_lower_bound.png.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from logconcave import lower_bound, family_size, kappa_where_nontrivial

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)

kappas = np.geomspace(1.5, 1e100, 500)
plt.figure(figsize=(7, 4))
plt.plot(np.log10(kappas), lower_bound(kappas), lw=2)
plt.axhline(0, color="grey", ls=":")
plt.xlabel(r"$\log_{10} \kappa$")
plt.ylabel("explicit lower bound on query number n")
plt.title("The explicit $\\Omega(\\log\\log\\kappa)$ bound is vacuous "
          "for practical $\\kappa$")
plt.tight_layout(); plt.savefig(FIG / "fig6_lower_bound.png", dpi=150)
plt.close()

print(f"[lower bound]  n(kappa=1e12)  = {lower_bound(1e12):.4f}")
print(f"[lower bound]  n(kappa=1e100) = {lower_bound(1e100):.4f}")
print(f"[lower bound]  bound exceeds 1 only around log10(kappa) ~ "
      f"{kappa_where_nontrivial():.3e}")
print(f"[lower bound]  family size m at kappa=200: {family_size(200):.0f}")
