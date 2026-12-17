"""Tests of gamma_mode="vector" and the Gibbs-style blocks/oversample moves.

Same tiny 2-D Gaussian as test_sampler.py (exact ln Z known), run with every
combination of {clustering, gamma_mode, blocks} that the two features can take,
plus the input validation each one does.
"""

import jax
import jax.numpy as jnp
import pytest

from nestde import sampler as dn

D, N, K, M = 2, 60, 15, 4
SIGMA = 0.1
TRUE_LOGZ = 2 * jnp.log(SIGMA * jnp.sqrt(2 * jnp.pi))
BLOCKS = [[0], [1]]


def shift(u):
    return u + 5.0


def loglike(theta):
    return -0.5 * jnp.sum(((theta - 5.5) / SIGMA) ** 2)


@pytest.mark.parametrize("clustering", [False, True])
@pytest.mark.parametrize("gamma_mode", ["scalar", "vector"])
def test_gamma_mode_gives_a_valid_run(clustering, gamma_mode):
    run = dn.make_sampler(
        loglike, D, prior_transform=shift, nlive=N, nbatch=K, nsteps=M,
        clustering=clustering, gamma_mode=gamma_mode,
    )
    res = run(jax.random.key(0))
    assert bool(jnp.all(jnp.isfinite(res.u))) and bool(jnp.all(jnp.isfinite(res.logl)))
    assert abs(float(res.logz) - TRUE_LOGZ) < 1.0


@pytest.mark.parametrize("clustering", [False, True])
@pytest.mark.parametrize("oversample", [None, [1, 3]])
def test_blocks_give_a_valid_run(clustering, oversample):
    run = dn.make_sampler(
        loglike, D, prior_transform=shift, nlive=N, nbatch=K, nsteps=M,
        clustering=clustering, blocks=BLOCKS, oversample=oversample,
    )
    res = run(jax.random.key(0))
    assert bool(jnp.all(jnp.isfinite(res.u))) and bool(jnp.all(jnp.isfinite(res.logl)))
    assert abs(float(res.logz) - TRUE_LOGZ) < 1.0


def test_blocks_and_vector_gamma_combine():
    run = dn.make_sampler(
        loglike, D, prior_transform=shift, nlive=N, nbatch=K, nsteps=M,
        clustering=True, blocks=BLOCKS, gamma_mode="vector",
    )
    res = run(jax.random.key(0))
    assert bool(jnp.all(jnp.isfinite(res.u))) and bool(jnp.all(jnp.isfinite(res.logl)))


def test_bad_gamma_mode_is_rejected():
    with pytest.raises(ValueError, match="gamma_mode"):
        dn.make_sampler(loglike, D, gamma_mode="nope")


def test_blocks_must_partition_every_dim_once():
    with pytest.raises(ValueError, match="partition"):
        dn.make_sampler(loglike, D, blocks=[[0]])  # dim 1 missing
    with pytest.raises(ValueError, match="partition"):
        dn.make_sampler(loglike, D, blocks=[[0], [0, 1]])  # dim 0 twice


def test_oversample_must_match_blocks():
    with pytest.raises(ValueError, match="oversample"):
        dn.make_sampler(loglike, D, blocks=BLOCKS, oversample=[1, 1, 1])
