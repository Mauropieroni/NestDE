"""Evidence and posterior of a 15-dimensional Gaussian, whose ln Z is known exactly."""

import jax
import jax.numpy as jnp

from nestde import evidence, make_sampler, posterior

jax.config.update("jax_enable_x64", True)

# Gaussian of width s centered in the unit hypercube: ln Z = d ln(s sqrt(2 pi))
d, s = 15, 0.05

# number of live points N (the default would be max(500, 20 d))
nlive = max(10 * d, 5000)


def loglike(u):
    """Log-likelihood of one point of the unit hypercube, shape (d,) -> float."""
    return -0.5 * jnp.sum(((u - 0.5) / s) ** 2)


run = make_sampler(loglike, d, nlive=nlive)
res = run(jax.random.key(0))
# error from simulating the shrinkage of the prior volume
logz, err = evidence(res, jax.random.key(1))
x, ess = posterior(res, jax.random.key(2), nsamples=5000)
exact = d * jnp.log(s * jnp.sqrt(2 * jnp.pi))
print(f"logZ = {logz:.3f} +- {err:.3f}   (exact {exact:.3f})")
print(
    f"posterior mean {x.mean():.3f} (0.5), std {x.std(0).mean():.4f} ({s}), "
    f"ESS {ess:.0f}, {int(res.neval)} likelihood evaluations"
)
