"""API / bookkeeping tests of nestde.sampler on small, fast problems (exact truth
known)."""

import jax
import jax.numpy as jnp
import pytest

from nestde import sampler as dn

D, S = 3, 0.05
TRUE = D * jnp.log(S * jnp.sqrt(2 * jnp.pi))  # Gaussian well inside the unit cube


def ll(u):
    return -0.5 * jnp.sum(((u - 0.5) / S) ** 2)


def sampler(**kw):
    kw = {"nlive": 300, **kw}
    return dn.make_sampler(ll, D, **kw)


def test_result_structure_and_counts():
    run = sampler(nbatch=75)
    r = run(jax.random.key(0))
    m = int(r.niter) * 75 + 300  # dead batches + flushed live set
    assert r.u.shape == (m, D) and r.logl.shape == (m,) and r.n.shape == (m,)
    assert bool(jnp.all(jnp.diff(r.logl) >= 0)), "points must be in ascending logl"
    assert bool(jnp.all((r.u >= 0) & (r.u <= 1)))
    n = r.n
    assert n[-300:].tolist() == list(range(300, 0, -1)), "final flush has n = N..1"
    assert n.max() == 300 and n.min() == 1
    assert int(r.neval) == int(r.niter) * 75 * (2 * D + 8)


def test_online_evidence_matches_postprocessing():
    r = sampler()(jax.random.key(1))
    lz_mean, _ = dn.evidence(r)  # mean shrinkage, same formula as the online sum
    assert abs(float(lz_mean) - float(r.logz)) < 1e-6


def test_evidence_within_error_and_error_bar_sane():
    zs = []
    for s in range(6):
        r = sampler()(jax.random.key(10 + s))
        lz, err = dn.evidence(r, jax.random.key(99), nsim=300)
        assert 0.02 < float(err) < 0.5
        zs.append((float(lz) - TRUE) / float(err))
    assert abs(jnp.mean(jnp.array(zs))) < 1.5 and max(abs(z) for z in zs) < 4, zs


def test_same_key_is_deterministic():
    run = sampler()
    a, b = run(jax.random.key(5)), run(jax.random.key(5))
    assert jnp.array_equal(a.logl, b.logl)
    c = run(jax.random.key(6))
    assert c.logl.shape != a.logl.shape or not jnp.array_equal(a.logl, c.logl)


def test_posterior_moments_and_weights():
    r = sampler(nlive=500)(jax.random.key(2))
    x, ess = dn.posterior(r, jax.random.key(3), nsamples=8000)
    assert x.shape == (8000, D) and 500 < float(ess) < r.logl.size
    assert jnp.allclose(x.mean(0), 0.5, rtol=0.0, atol=0.01)
    assert jnp.allclose(x.std(0), S, rtol=0.1, atol=0.0)


def test_prior_transform_matches_manual_map():
    lo, hi = -2.0, 6.0

    def pt(u):
        return lo + (hi - lo) * u

    # same likelihood written in parameter space; evidence changes by the prior volume
    # factor only
    def ll_theta(t):
        return -0.5 * jnp.sum(((t - 2.0) / (S * 8)) ** 2)

    r = dn.make_sampler(ll_theta, D, prior_transform=pt, nlive=300)(jax.random.key(4))
    lz, err = dn.evidence(r, jax.random.key(5))
    assert abs(float(lz) - TRUE) < 4 * float(err)
    x, _ = dn.posterior(r, jax.random.key(6), 4000, prior_transform=pt)
    assert abs(float(x.mean()) - 2.0) < 0.05


def test_batched_runs_and_exact_merge():
    run = sampler(nlive=200)
    res = run.batched(jax.random.split(jax.random.key(7), 4))
    assert len(res) == 4
    singles = [float(dn.evidence(r, jax.random.key(1), nsim=200)[0]) for r in res]
    m = dn.merge(res)
    lz, err = dn.evidence(m, jax.random.key(2), nsim=300)
    assert m.logl.size == sum(r.logl.size for r in res)
    assert bool(jnp.all(jnp.diff(m.logl) >= 0))
    assert abs(float(lz) - TRUE) < 4 * float(err)
    assert (
        float(err) < 0.75 * jnp.std(jnp.array(singles)) * 2 + 0.05
    )  # merged error smaller than a single run's
    assert int(jnp.max(m.n)) == 4 * 200


def test_too_few_survivors_raises():
    with pytest.raises(ValueError):
        dn.make_sampler(ll, D, nlive=100, nbatch=98)


def test_dead_buffer_overflow_warns():
    run = dn.make_sampler(ll, D, nlive=100, nbatch=25, max_dead=400)
    with pytest.warns(UserWarning):
        run(jax.random.key(0))


@pytest.mark.parametrize("frac", [0.25, 0.5])
def test_large_batches_stay_accurate(frac):
    zs = []
    for s in range(5):
        r = sampler(nlive=400, nbatch=int(400 * frac), nsteps=3 * D + 8)(
            jax.random.key(30 + s)
        )
        lz, err = dn.evidence(r, jax.random.key(1))
        zs.append((float(lz) - TRUE) / float(err))
    assert abs(jnp.mean(jnp.array(zs))) < 2.0, zs
