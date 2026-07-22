# Query-Efficient Sampling from 1-D Strongly Log-Concave Distributions

Python implementation of my MSc thesis (University of Warwick, Dept. of Statistics):
**“Query complexity for 1-dimensional strong log-concave functions”** — a study and
implementation of

> S. Chewi, P. Gerber, C. Lu, T. Le Gouic, P. Rigollet.
> *The query complexity of sampling from strongly log-concave distributions in one dimension.*
> COLT 2022. [[paper]](https://proceedings.mlr.press/v178/chewi22a.html)

The full thesis is included at [`paper/thesis.pdf`](paper/thesis.pdf).
The original research code was written in R; this repository is a clean,
tested re-implementation in Python (NumPy/SciPy), with the thesis's
experiments reproduced end to end.

## Problem

Given oracle access to a potential `V` (values of `V`, `V'`, `V''` at points you
choose) with `p(x) ∝ exp(-V(x))`, `V` α-strongly convex and β-smooth
(condition number `κ = β/α`): **how many oracle queries are needed to output
one sample from `p`?**

* **Lower bound (thesis Ch. 2).** Any sampler that lands within total-variation
  distance 1/64 of the target needs `Ω(log log κ)` queries. The proof builds a
  family of `m ≈ ½ log₂(2κ)` potentials whose curvature oscillates between `1`
  and `κ` on dyadic intervals, reduces sampling to *identifying* the family
  member, and bounds the identification probability with Fano's inequality.
  The thesis writes out all constants explicitly and observes that the explicit
  bound is vacuous (< 1 query) until `κ` is astronomically large
  (`log₁₀ κ ~ 10⁷²`) — an honest caveat on asymptotic lower bounds. It also
  notes the bound survives for *exact* samplers with constant 1/32.
* **Upper bound (thesis Ch. 3).** A matching `O(log log κ)` algorithm:
  binary-search for two "nail points" `x₋, x₊` where `V` first reaches ½
  (`O(log log κ)` queries), glue Gaussian-type tails onto a flat middle to get
  an envelope `q̃ ≥ p̃`, then rejection-sample with `O(1)` expected accept
  rounds. **Contribution of the thesis:** Chewi et al. leave "sample from `q̃`"
  unspecified — and `q̃` has no tractable inverse CDF. The thesis closes this
  gap with a *second* rejection layer: a piecewise
  exponential–uniform–exponential proposal `g ≥ q̃` that admits exact
  inverse-CDF sampling and costs **zero** extra oracle queries.
* **Several dimensions (thesis Ch. 4).** The 1-D restriction of a strongly
  log-concave density along any line is again strongly log-concave, so the 1-D
  sampler slots into **hit-and-run** as its line-sampling step. Implemented
  here for Gaussians on `R²` and for a Gaussian restricted to the unit disc
  (infinite potential outside the ball).

## The two-layer construction

![envelopes](figures/fig1_envelopes.png)

`target ≤ envelope ≤ proposal` everywhere; only the outermost accept test
queries the oracle, and only the binary search for `x₋, x₊` depends on `κ`.

## Results (all reproducible via `python experiments/run_all.py`)

| Experiment | Result | Thesis reference |
|---|---|---|
| Standard normal, `κ=1`, 10 000 samples | **1.50** oracle queries/sample, binary search free; KS `p = 0.93` | 1.517 queries/sample |
| Naive rejection baseline (N(0,3²) proposal) | 4.50 queries/sample | — |
| `κ` sweep 1 → 200 (same target, looser bound) | mean queries 1.53 → 6.43, `log log` growth | Fig. "κ against complexity" |
| Bayesian logistic posterior (5-pt toy data, computable `κ = 14.75`) | sample mean −0.042 vs exact −0.044 | §3.2 (thesis sample mean 0.7242 is flagged there as distorted) |
| Recentering ablation (skip Step 0) | visible drift: mean 0.68 vs true 0.8 | drift phenomenon of §3.2 |
| Hit-and-run on `N(0, I₂)`, 8 000 steps | 8.6 queries/step; marginal KS `p = 0.84 / 0.65` | Ch. 4 |
| Hit-and-run on the unit disc | all samples inside; boundary reached | Ch. 4 |
| Explicit lower bound curve | `n(10¹⁰⁰) < 0`; exceeds 1 only near `log₁₀ κ ≈ 2·10⁷²` | Ch. 2 closing remark |

Correctness is enforced by the test suite (`pytest`): envelope domination is
checked pointwise, every sampler is KS-tested against its target law, the
logistic posterior is cross-checked against dense numerical integration, and
the disc chain is verified to respect its support.

## Repository layout

```
logconcave/
  potentials.py    query-counting Oracle, Step-0 preprocessing, logistic posterior
  rejection.py     the O(log log κ) two-layer rejection sampler + naive baseline
  hit_and_run.py   hit-and-run with the 1-D sampler along each line
  lower_bound.py   explicit Fano lower bound n(κ) and the hard-family size m(κ)
experiments/       four scripts reproducing every figure + run_all.py
tests/             pytest suite (8 tests)
figures/           generated output
paper/thesis.pdf   the thesis itself
```

## Quick start

```bash
pip install -r requirements.txt
pytest                              # 8 tests, ~5 s
python experiments/run_all.py       # regenerates figures/ and prints all numbers
```

Minimal usage:

```python
import numpy as np
from logconcave import Oracle, preprocess_potential, sample

V = lambda x: 0.5 * x**2 + np.cos(x) + 1.0        # any 1-strongly-convex potential
Vt, back, mode = preprocess_potential(V, alpha=1.0)
xs, queries = sample(Oracle(V=Vt), kappa=2.0, n=1000)
xs = np.array([back(x) for x in xs])              # samples from exp(-V), normalised free
print(queries.mean(), "oracle queries per exact sample")
```

## Notes on the port

Beyond translation, the port fixes two defects found in the original R code
(left/right tail masses of the hit-and-run proposal were swapped; the dyadic
expansion tested `V(b + 2^i)/√κ` instead of `V(b + 2^i/√κ)`), replaces the
level-set search with a guaranteed-terminating bisection, and adds the
mode-recentering preprocessing (`Step 0`) as an explicit, reusable function —
the ablation above shows why it matters.

## References

- Chewi, Gerber, Lu, Le Gouic, Rigollet (2022). *The query complexity of sampling from strongly log-concave distributions in one dimension.* COLT.
- Chewi, de Dios Pont, Li, Lu, Narayanan (2024). *Query lower bounds for log-concave sampling.* J. ACM 71(4).
- Lovász (1999). *Hit-and-run mixes fast.* Math. Programming 86.
- Gilks & Wild (1992). *Adaptive rejection sampling for Gibbs sampling.* JRSS-C 41(2).
- Cover & Thomas (2006). *Elements of Information Theory.* Wiley.
