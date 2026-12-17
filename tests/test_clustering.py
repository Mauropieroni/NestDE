"""Tests of clustering=True: dynamic clusters (hill-valley) and affine jumps.

Two Gaussians of different width (0.03 and 0.06) and equal weight in 3-D: translations
do not map one mode onto the other, the affine jumps do.  Small runs, loose checks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

import nestde
from nestde import sampler as dn

D = 3
C = jnp.array([[0.3] * D, [0.7] * D])
S = jnp.array([0.03, 0.06])
MAKERS = [dn.make_sampler, nestde.make_sampler]


def loglike(u):
    r2 = jnp.sum((u - C) ** 2, 1)
    lnorm = D * jnp.log(S * jnp.sqrt(2 * jnp.pi))
    return logsumexp(jnp.log(0.5) - 0.5 * r2 / S**2 - lnorm)


def mode0_weight(res):
    _, logw = dn._dlogx_and_logw(res.logl, res.n)
    p = np.exp(np.asarray(logw - logw.max()))
    near0 = np.linalg.norm(np.asarray(res.u) - 0.3, axis=1) < 0.3
    return p[near0].sum() / p.sum()


@pytest.mark.parametrize("make", MAKERS)
def test_two_modes(make):
    run = make(loglike, D, nlive=400, nbatch=100, nsteps=20, clustering=True)
    res = run(jax.random.key(0))
    assert bool(jnp.all(jnp.isfinite(res.u))) and bool(jnp.all(jnp.isfinite(res.logl)))
    assert abs(float(res.logz)) < 0.5  # exact ln Z = 0
    assert abs(mode0_weight(res) - 0.5) < 0.1
    if getattr(res, "diag", None) is not None:
        assert np.nanmax(np.asarray(res.diag["jump_acc"])) > 0  # jumps accepted


@pytest.mark.parametrize("make", MAKERS)
def test_one_mode(make):
    # one cluster: the moves reduce to the default ones
    def ll1(u):
        lnorm = D * jnp.log(0.05 * jnp.sqrt(2 * jnp.pi))
        return -0.5 * jnp.sum(((u - 0.5) / 0.05) ** 2) - lnorm

    run = make(ll1, D, nlive=400, nbatch=100, nsteps=20, clustering=True)
    assert abs(float(run(jax.random.key(2)).logz)) < 0.4


def test_neval_counts_the_clustering():
    run = dn.make_sampler(loglike, D, nlive=400, nbatch=100, nsteps=20, clustering=True)
    res = run(jax.random.key(4))
    # (N - K) survivors x 4 neighbours, one midpoint each, per iteration
    assert int(res.neval) == int(res.niter) * (100 * 20 + 300 * 4)


def test_affine_jump_is_an_involution():
    # the jump k -> j followed by j -> k returns the point, with opposite log-ratios
    key = jax.random.key(3)
    a = jax.random.normal(key, (40, D)) * 0.05 + 0.3
    scale = jnp.array([0.1, 0.02, 0.05])
    b = jax.random.normal(jax.random.fold_in(key, 1), (40, D)) * scale + 0.7
    labels = jnp.concatenate([jnp.zeros(40, jnp.int32), jnp.full(40, 40, jnp.int32)])
    st = dn._affine_stats(jnp.concatenate([a, b]), labels)
    assert int(st.nvalid) == 2
    x = a[:5]
    y, j, logacc, can = dn._affine_jump(x, labels[:5], jnp.full(5, 0.3), st)
    assert bool(jnp.all(can)) and bool(jnp.all(j == 40))
    x2, k, logacc2, _ = dn._affine_jump(y, j, jnp.full(5, 0.3), st)
    assert bool(jnp.all(k == 0))
    np.testing.assert_allclose(np.asarray(x2), np.asarray(x), atol=1e-10)
    np.testing.assert_allclose(np.asarray(logacc + logacc2), 0.0, atol=1e-12)


def test_hillvalley_separates_components():
    key = jax.random.key(7)
    z = jax.random.normal(key, (300, D))
    z = z / jnp.linalg.norm(z, axis=1, keepdims=True)
    r = jax.random.uniform(jax.random.fold_in(key, 1), (300, 1)) ** (1 / D)
    x = 0.05 * z * r + jnp.where(jnp.arange(300)[:, None] < 150, 0.3, 0.7)
    ll = jax.vmap(lambda u: -jnp.min(jnp.sum((u - C) ** 2, 1)))
    lab = np.asarray(dn._hillvalley_labels(x, ll, -0.05**2))
    assert len(np.unique(lab[:150])) == 1 and len(np.unique(lab[150:])) == 1
    assert lab[0] != lab[150]


def test_hillvalley_keeps_thin_shell_whole():
    # chords of a thin shell leave it; the guard keeps the shell in one piece
    d = 10
    z = jax.random.normal(jax.random.key(8), (400, d))
    x = 0.5 + 0.2 * z / jnp.linalg.norm(z, axis=1, keepdims=True)

    def ll1(u):
        return -(((jnp.linalg.norm(u - 0.5) - 0.2) / 0.002) ** 2)

    lab = np.asarray(dn._hillvalley_labels(x, jax.vmap(ll1), -1.0))
    assert len(np.unique(lab)) == 1


def test_hillvalley_keeps_small_far_mode_apart():
    # 5 points of a separate tight mode far from a big blob stay their own cluster
    key = jax.random.key(9)
    big = 0.7 + 0.05 * jax.random.normal(key, (200, D))
    small = 0.2 + 0.005 * jax.random.normal(jax.random.fold_in(key, 1), (5, D))
    x = jnp.concatenate([big, small])
    centres = jnp.array([[0.7] * D, [0.2] * D])

    def ll1(u):
        return -jnp.min(jnp.sum((u - centres) ** 2, 1) / jnp.array([0.05, 0.005]) ** 2)

    lab = np.asarray(dn._hillvalley_labels(x, jax.vmap(ll1), -16.0))
    assert len(np.unique(lab[200:])) == 1 and lab[200] not in set(lab[:200])
