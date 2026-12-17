"""Tests of the split of the survivors into the clones C and the donors D.

The split is random: C and D are a uniformly random half of the survivors each,
independent of the likelihood ranks, in both samplers and with clustering on or off.
Same tiny 2-D problem as tests/test_sampler.py (exact logZ = 2 log(0.1 sqrt(2 pi)),
prior theta = u + 5).
"""

import inspect
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nestde
from nestde import adaptive as da
from nestde import sampler as ds
from nestde.sampler import _split_survivors

D, N, K, M = 2, 60, 15, 4
SIGMA = 0.1
TRUE_LOGZ = float(2 * jnp.log(SIGMA * jnp.sqrt(2 * jnp.pi)))

pytestmark = pytest.mark.filterwarnings("ignore:under-mixing diagnostics")


def shift(u):
    return u + 5.0


def loglike(theta):
    return -0.5 * jnp.sum(((theta - 5.5) / SIGMA) ** 2)


KW: dict[str, Any] = dict(prior_transform=shift, nlive=N, nbatch=K, nsteps=M)


@pytest.mark.parametrize("S", [6, 7])
def test_split_is_a_uniformly_random_half(S):
    """Every ordered pair of survivors (i in C, j in D) is equally likely."""
    Kd, H, n = 5, S // 2, 20000
    keys = jax.random.split(jax.random.key(0), n)
    picks = np.asarray(jax.vmap(lambda k: _split_survivors(k, S, Kd, H))(keys))
    assert picks.shape == (n, H, 2)
    assert picks.min() >= Kd and picks.max() < Kd + S
    assert all(len(set(p.ravel())) == 2 * H for p in picks[:200])  # no repeats
    inC = np.zeros((n, S), bool)
    inD = np.zeros((n, S), bool)
    np.put_along_axis(inC, picks[:, :, 0] - Kd, True, axis=1)
    np.put_along_axis(inD, picks[:, :, 1] - Kd, True, axis=1)
    pC = inC.mean(0)
    assert np.allclose(pC, H / S, atol=0.015)  # every survivor in C w.p. H / S
    joint = (inC[:, :, None] & inD[:, None, :]).mean(0)  # P(i in C, j in D)
    off = ~np.eye(S, dtype=bool)
    assert np.allclose(joint[off], H * H / (S * (S - 1)), atol=0.015)


def test_split_cannot_be_chosen():
    assert "random_split" not in da.DEFAULT_ADAPT
    for f in (ds.make_sampler, da.make_sampler):
        assert not any("split" in p for p in inspect.signature(f).parameters)


@pytest.mark.parametrize(
    "kind,clustering", [("adaptive", False), ("fixed", False), ("adaptive", True)]
)
def test_runs_recover_logz(kind, clustering):
    make = da.make_sampler if kind == "adaptive" else ds.make_sampler
    run = make(loglike, D, clustering=clustering, **KW)
    r = run(jax.random.key(1))
    assert bool(jnp.all(jnp.diff(r.logl) >= 0))
    assert bool(jnp.all((r.u >= 0.0) & (r.u <= 1.0)))
    zs = []
    for s in range(8):
        lz, err = nestde.evidence(run(jax.random.key(s)), jax.random.key(100 + s))
        zs.append((float(lz) - TRUE_LOGZ) / float(err))
    assert abs(sum(zs) / len(zs)) < 2.5 / len(zs) ** 0.5 + 0.5  # bias within errors
