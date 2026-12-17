"""Smallest useful example: evidence and posterior of a 5-D Gaussian (exact logZ
known)."""

import jax
import jax.numpy as jnp

from denest import evidence, make_sampler, posterior

jax.config.update("jax_enable_x64", True)

# Gaussian of width s centred in the unit cube: logZ = d * log(s * sqrt(2 pi))
d, s = 15, 0.05

# Number of live points: 10 * d is a good starting point, but less than 1000 is not
# recommended for d > 10 (the sampler will converge but the error bar will be
# underestimated).
nlive = max(10 * d, 5000)


def loglike(u):
    """One point of the unit cube -> scalar (vmapped over the walkers internally)."""
    return -0.5 * jnp.sum(((u - 0.5) / s) ** 2)


run = make_sampler(loglike, d, nlive=nlive)
res = run(jax.random.key(0))
# error bar from sampling the volume shrinkage
logz, err = evidence(res, jax.random.key(1))
x, ess = posterior(res, jax.random.key(2), nsamples=5000)
exact = d * jnp.log(s * jnp.sqrt(2 * jnp.pi))
print(f"logZ = {logz:.3f} +- {err:.3f}   (exact {exact:.3f})")
print(
    f"posterior mean {x.mean():.3f} (0.5), std {x.std(0).mean():.4f} ({s}), "
    f"ESS {ess:.0f}, {int(res.neval)} likelihood evaluations"
)
