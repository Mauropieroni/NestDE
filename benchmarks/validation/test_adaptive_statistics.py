"""Tests of the adaptive-step sampler (denest.adaptive): same API and statistics as the
fixed one."""

import jax
import jax.numpy as jnp
import pytest

from denest import adaptive as da
import hard_suite as hs

BANDIT = {"arms": "bandit"}


def zscores(problem, seeds, **kw):
    run = da.make_sampler(problem.loglike, problem.ndim, **kw)
    out = []
    for s in seeds:
        r = run(jax.random.key(s))
        lz, err = da.evidence(r, jax.random.key(100 + s), nsim=300)
        out.append((float(lz) - problem.logz, float(err)))
    return jnp.array(out)


def test_bandit_gaussian_evidence_and_posterior():
    p = hs.gaussian_ar1(d=5, s=0.05, rho=0.0)
    run = da.make_sampler(p.loglike, 5, nlive=300, nsteps=15, adapt=BANDIT)
    res = [run(jax.random.key(s)) for s in range(4)]
    dev = jnp.array(
        [float(da.evidence(r, jax.random.key(1), nsim=300)[0]) - p.logz for r in res]
    )
    err = jnp.array(
        [float(da.evidence(r, jax.random.key(1), nsim=300)[1]) for r in res]
    )
    assert abs(dev.mean()) < 3 * err.mean() / 2 and jnp.all(jnp.abs(dev) < 4 * err), (
        dev,
        err,
    )
    x, ess = da.posterior(res[0], jax.random.key(2), 5000)
    assert jnp.allclose(x.mean(0), 0.5, rtol=0.0, atol=0.01)
    assert jnp.allclose(x.std(0), 0.05, rtol=0.12, atol=0.0)


# the under-mixing alarm is noisy at small nlive and blind to slow bias
# (docs/ADAPTATION.md); this test asserts the bias itself
@pytest.mark.filterwarnings("ignore:under-mixing diagnostics")
def test_bandit_correlated_gaussian_d10_low_bias():
    """AR(1), rho=0.9, d=10, nlive = 10 d, steps = 3 d: bias small compared with the
    error bar."""
    p = hs.gaussian_ar1(d=10, s=0.05, rho=0.9)
    zs = zscores(p, range(6), nlive=100, nsteps=30, adapt=BANDIT)
    bias = zs[:, 0].mean()
    assert abs(bias) < 0.8, zs  # nats; fixed 1d steps would be several nats off


def test_result_bookkeeping_and_batched_merge():
    p = hs.gaussian_ar1(d=3, s=0.05, rho=0.0)
    run = da.make_sampler(p.loglike, 3, nlive=150, nsteps=12, adapt=BANDIT)
    res = run.batched(jax.random.split(jax.random.key(3), 3))
    for r in res:
        assert bool(jnp.all(jnp.diff(r.logl) >= 0))
        assert int(r.n.max()) == 150 and int(r.n.min()) == 1
    m = da.merge(res)
    lz, err = da.evidence(m, jax.random.key(4), nsim=300)
    assert abs(float(lz) - p.logz) < 4 * float(err)
    assert int(m.n.max()) == 3 * 150


@pytest.mark.parametrize("adapt", [{"arms": "rm"}, {"arms": "bandit", "local": True}])
def test_ablation_variants_run_and_are_sane(adapt):
    p = hs.gaussian_ar1(d=3, s=0.05, rho=0.0)
    run = da.make_sampler(p.loglike, 3, nlive=200, nsteps=15, adapt=adapt)
    r = run(jax.random.key(0))
    lz, err = da.evidence(r, jax.random.key(1), nsim=200)
    assert jnp.isfinite(lz) and abs(float(lz) - p.logz) < 5 * float(err) + 0.3


def test_same_key_deterministic():
    p = hs.gaussian_ar1(d=3, s=0.05, rho=0.0)
    run = da.make_sampler(p.loglike, 3, nlive=150, nsteps=12, adapt=BANDIT)
    a, b = run(jax.random.key(9)), run(jax.random.key(9))
    assert jnp.array_equal(a.logl, b.logl)
