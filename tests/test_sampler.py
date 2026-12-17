"""Unit tests of nestde.sampler.make_sampler on a tiny 2-D problem.

The problem: a Gaussian of width 0.1 centred at theta = (5.5, 5.5) with the prior
theta = u + 5 (u uniform in the unit cube), so the exact evidence is
Z = (0.1 * sqrt(2 pi))^2 and the posterior mean of u is (0.5, 0.5).  One module-scoped
sampler and three of its runs serve all tests (one compile).
"""

import warnings

import jax
import jax.numpy as jnp
import pytest

from nestde import sampler as dn

D, N, K, M = 2, 60, 15, 4  # dimension, live points, batch size, DE steps per walker
SIGMA = 0.1
TRUE_LOGZ = 2 * jnp.log(SIGMA * jnp.sqrt(2 * jnp.pi))

evidence = jax.jit(dn.evidence, static_argnames="nsim")


def shift(u):  # prior transform: unit cube -> [5, 6]^2
    return u + 5.0


def loglike(theta):
    return -0.5 * jnp.sum(((theta - 5.5) / SIGMA) ** 2)


@pytest.fixture(scope="module")
def run():
    return dn.make_sampler(
        loglike, D, prior_transform=shift, nlive=N, nbatch=K, nsteps=M
    )


@pytest.fixture(scope="module")
def res(run):
    return run(jax.random.key(0))


# ------------------------------------------------------------- structure
def test_result_shapes_follow_iterations(res):
    size = int(res.niter) * K + N  # dead batches plus the flushed live set
    assert int(res.niter) >= 1
    assert res.u.shape == (size, D)
    assert res.logl.shape == (size,) and res.n.shape == (size,)
    assert res.logz.shape == ()


def test_points_are_sorted_and_inside_the_unit_cube(res):
    assert bool(jnp.all(jnp.diff(res.logl) >= 0))  # ascending log-likelihood
    assert bool(jnp.all((res.u >= 0.0) & (res.u <= 1.0)))
    assert res.u.dtype == jnp.result_type(float)


def test_live_counts_final_flush_and_bounds(res):
    assert jnp.array_equal(res.n[-N:], jnp.arange(N, 0, -1))  # flush: N, N-1, ..., 1
    assert int(res.n.max()) == N and int(res.n.min()) == 1
    # every batch of K dead points has n = N, N-1, ..., N-K+1
    first = res.n[: int(res.niter) * K].reshape(int(res.niter), K)
    assert bool(jnp.all(first == jnp.arange(N, N - K, -1)))


def test_evaluation_and_acceptance_counts(res):
    assert int(res.neval) == int(res.niter) * K * M
    assert 0 < int(res.nacc) <= int(res.neval)


def test_logl_is_the_likelihood_of_the_transformed_points(res):
    # the sampler works in the unit cube; the likelihood must see u + 5
    assert jnp.allclose(res.logl, jax.vmap(loglike)(shift(res.u)), atol=1e-9)


def test_online_evidence_matches_postprocessed_mean_shrinkage(res):
    logz, err = dn.evidence(res)
    assert jnp.allclose(res.logz, logz, atol=1e-8)
    assert jnp.isnan(err)


# ---------------------------------------------------------- reproducibility
def test_same_key_same_result_different_key_different_result(run, res):
    again = run(jax.random.key(0))
    other = run(jax.random.key(1))
    assert jnp.array_equal(res.logl, again.logl) and jnp.array_equal(res.u, again.u)
    assert res.logl.shape != other.logl.shape or not jnp.array_equal(
        res.logl, other.logl
    )


# ----------------------------------------------------------- end-to-end
def test_end_to_end_evidence_and_posterior_mean(res):
    logz, err = evidence(res, jax.random.key(1), nsim=200)
    assert 0.05 < err < 0.5  # error bar ~ sqrt(H / N) with H ~ 2.8 nats
    assert abs(logz - TRUE_LOGZ) < 4 * err
    x, ess = dn.posterior(res, jax.random.key(2), 1000, prior_transform=shift)
    assert jnp.allclose(x.mean(0), 5.5, atol=0.03)
    assert jnp.allclose(x.std(0), SIGMA, rtol=0.3)
    assert 100 < ess < res.logl.size


# -------------------------------------------------------------- batched
def test_batched_returns_independent_runs_that_merge(run):
    keys = jax.random.split(jax.random.key(3), 3)
    runs = run.batched(keys)
    assert len(runs) == 3
    assert not jnp.array_equal(runs[0].u[:5], runs[1].u[:5])  # different keys
    merged = dn.merge(runs)
    assert int(merged.n.max()) == 3 * N  # three pooled live sets
    assert merged.logl.size == sum(r.logl.size for r in runs)
    assert bool(jnp.all(jnp.diff(merged.logl) >= 0))
    logz, err = evidence(merged, jax.random.key(4), nsim=200)
    assert abs(logz - TRUE_LOGZ) < 4 * err


# ------------------------------------------------------------- arguments
def test_too_few_survivors_raises():
    with pytest.raises(ValueError, match="survivors"):
        dn.make_sampler(loglike, D, nlive=20, nbatch=17)  # 3 survivors < 4


def test_dead_buffer_overflow_warns():
    small = dn.make_sampler(
        loglike, D, prior_transform=shift, nlive=20, nbatch=5, nsteps=2, max_dead=40
    )
    with pytest.warns(UserWarning, match="max_dead"):
        r = small(jax.random.key(0))
    assert int(r.niter) == (40 - 20) // 5  # stopped by the buffer, not converged


def test_no_warning_when_the_buffer_is_large_enough(run):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(jax.random.key(5))


# -------------------------------------------------------------- clustering
def test_clustering_still_converges():
    # a single unimodal blob: one cluster, the moves are the default ones; the run
    # must stay valid and converge to the right evidence
    run = dn.make_sampler(
        loglike, D, prior_transform=shift, nlive=N, nbatch=K, nsteps=M, clustering=True
    )
    res = run(jax.random.key(0))
    assert bool(jnp.all(jnp.isfinite(res.u))) and bool(jnp.all(jnp.isfinite(res.logl)))
    logz, err = evidence(res, jax.random.key(1), nsim=200)
    assert abs(logz - TRUE_LOGZ) < 4 * err
