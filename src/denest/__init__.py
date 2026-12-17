"""denest: differential-evolution nested sampling in pure JAX.

    import jax
    from denest import make_sampler, evidence, posterior

    # loglike: one point (ndim,) of the unit cube -> scalar
    run = make_sampler(loglike, ndim, nlive=10 * ndim)
    res = run(jax.random.key(0))
    logz, err = evidence(res, jax.random.key(1))
    samples, ess = posterior(res, jax.random.key(2), nsamples=5000)

`denest.sampler`   the fixed-step sampler (documented line by line);
`denest.adaptive`  the same sampler with an adaptive step-scale / crossover bandit
                   (recommended: `adapt={"arms": "bandit"}`, `nsteps = 3 * ndim`,
                   see docs/ADAPTATION.md).
"""

from . import adaptive, sampler
from .sampler import Result, evidence, evidence_runs, make_sampler, merge, posterior

__all__ = [
    "make_sampler",
    "evidence",
    "evidence_runs",
    "posterior",
    "merge",
    "Result",
    "sampler",
    "adaptive",
]
__version__ = "0.1.0"
