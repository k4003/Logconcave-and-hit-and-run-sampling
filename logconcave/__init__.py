"""logconcave: query-efficient sampling from strongly log-concave targets.

Python implementation of the algorithms in the MSc thesis
"Query complexity for 1-dimensional strong log-concave function"
(University of Warwick), which builds on Chewi et al. (COLT 2022).
"""

from .potentials import (Oracle, standard_normal_potential,
                         preprocess_potential, logistic_posterior_potential,
                         LOGISTIC_X, LOGISTIC_Y)
from .rejection import (sample, sample_one, naive_rejection,
                        envelope, proposal, RejectionResult)
from .lower_bound import lower_bound, family_size, kappa_where_nontrivial
from .hit_and_run import hit_and_run, HitAndRunResult

__all__ = [
    "Oracle", "standard_normal_potential", "preprocess_potential",
    "logistic_posterior_potential", "LOGISTIC_X", "LOGISTIC_Y",
    "sample", "sample_one", "naive_rejection", "envelope", "proposal",
    "RejectionResult", "lower_bound", "family_size",
    "kappa_where_nontrivial", "hit_and_run", "HitAndRunResult",
]

__version__ = "1.0.0"
