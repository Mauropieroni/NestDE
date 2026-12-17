"""Unit tests of nestde.adaptive.make_sampler (bandit over step scale and crossover).

Same tiny 2-D problem as tests/test_sampler.py (exact logZ = 2 log(0.1 sqrt(2 pi)),
prior theta = u + 5); one compiled bandit sampler is shared by all tests.
"""

import jax
import jax.numpy as jnp
import pytest

from nestde import adaptive as da

D, N, K, M = 2, 60, 15, 4
SIGMA = 0.1
TRUE_LOGZ = 2 * jnp.log(SIGMA * jnp.sqrt(2 * jnp.pi))

# the under-mixing alarm is unreliable at this size; the tests check the results
pytestmark = pytest.mark.filterwarnings("ignore:under-mixing diagnostics")


def shift(u):
    return u + 5.0


def loglike(theta):
    return -0.5 * jnp.sum(((theta - 5.5) / SIGMA) ** 2)


@pytest.fixture(scope="module")
def run():
    return da.make_sampler(
        loglike,
        D,
        prior_transform=shift,
        nlive=N,
        nbatch=K,
        nsteps=M,
        adapt={"arms": "bandit"},
    )


@pytest.fixture(scope="module")
def res(run):
    return run(jax.random.key(0))


# ------------------------------------------------------------- structure
def test_result_structure_matches_the_fixed_sampler(res):
    size = int(res.niter) * K + N
    assert res.u.shape == (size, D) and res.logl.shape == (size,)
    assert bool(jnp.all(jnp.diff(res.logl) >= 0))
    assert bool(jnp.all((res.u >= 0.0) & (res.u <= 1.0)))
    assert jnp.array_equal(res.n[-N:], jnp.arange(N, 0, -1))  # final flush
    assert int(res.n.max()) == N and int(res.n.min()) == 1
    assert jnp.allclose(res.logl, jax.vmap(loglike)(shift(res.u)), atol=1e-9)


def test_fixed_steps_are_all_used_and_counted(res):
    # steps=False: every generation takes exactly nsteps DE steps
    assert int(res.neval) == int(res.niter) * K * M
    assert res.diag["steps"].shape == (int(res.niter),)
    assert bool(jnp.all(res.diag["steps"] == M))
    assert 0 < int(res.nacc) <= int(res.neval)


def test_online_evidence_matches_postprocessing(res):
    logz, _ = da.evidence(res)
    assert jnp.allclose(res.logz, logz, atol=1e-8)


# ------------------------------------------------------------ diagnostics
def test_diagnostics_dict_has_the_documented_keys_and_shapes(res):
    it = int(res.niter)
    for key in ("steps", "R", "acc", "ref2", "p", "cen", "under_mixed"):
        assert key in res.diag, key
    for key in ("steps", "R", "acc", "ref2", "cen"):
        assert res.diag[key].shape == (it,), key
    assert bool(jnp.all((res.diag["acc"] >= 0) & (res.diag["acc"] <= 1)))
    assert bool(jnp.all(res.diag["ref2"] > 0))  # within-mode spread of the survivors
    assert jnp.isfinite(res.diag["ks"]) and res.diag["ks_thr"] > 0


def test_bandit_arm_table_has_one_arm_per_scale_and_crossover_pair(res):
    n_arms = len(da.DEFAULT_ADAPT["mult_levels"]) * len(da.DEFAULT_ADAPT["cr_levels"])
    assert n_arms == 24
    p = res.diag["p"]
    assert p.shape == (int(res.niter), n_arms)  # one probability per arm and generation
    assert bool(jnp.all(p > 0))  # exploration floor: no arm is ever switched off
    assert jnp.allclose(p.sum(1), 1.0, atol=1e-9)
    assert jnp.allclose(p[0], 1.0 / n_arms)  # generation 0 starts uniform


# ---------------------------------------------------- reproducibility, e2e
def test_same_key_same_result(run, res):
    again = run(jax.random.key(0))
    assert jnp.array_equal(res.logl, again.logl) and jnp.array_equal(res.u, again.u)
    assert jnp.array_equal(res.diag["p"], again.diag["p"])


def test_end_to_end_evidence_within_error_bar(res):
    logz, err = da.evidence(res, jax.random.key(1), nsim=200)
    assert 0.05 < err < 0.5
    assert abs(logz - TRUE_LOGZ) < 4 * err
    x, ess = da.posterior(res, jax.random.key(2), 1000, prior_transform=shift)
    assert jnp.allclose(x.mean(0), 5.5, atol=0.03)
    assert ess > 100


def test_batched_runs_merge_with_pooled_counts(run):
    runs = run.batched(jax.random.split(jax.random.key(3), 2))
    assert len(runs) == 2
    assert int(da.merge(runs).n.max()) == 2 * N


# ------------------------------------------------------------- arguments
def test_too_few_survivors_raises():
    with pytest.raises(ValueError, match="survivors"):
        da.make_sampler(loglike, D, nlive=20, nbatch=17)


def test_default_adapt_is_the_bandit():
    # see report.tex "Adaptive step strategy": baked in as the module default
    # after the small-to-large sweep found it a broad win (rosenbrock_chain
    # excepted -- pass adapt={"arms": "none"} there)
    ad = da.DEFAULT_ADAPT
    assert ad["arms"] == "bandit" and ad["steps"] is False and ad["local"] is False


def test_default_nsteps_is_max_3d_50_with_the_bandit_but_2d_plus_8_without():
    run_bandit = da.make_sampler(loglike, D, prior_transform=shift, nlive=N, nbatch=K)
    res = run_bandit(jax.random.key(0))
    assert res.diag is not None
    assert bool(jnp.all(res.diag["steps"] == max(3 * D, 50)))
    run_plain = da.make_sampler(
        loglike, D, prior_transform=shift, nlive=N, nbatch=K, adapt={"arms": "none"}
    )
    res2 = run_plain(jax.random.key(0))
    assert int(res2.neval) == int(res2.niter) * K * (2 * D + 8)


def test_default_settings():
    assert da.default_settings(2) == dict(nlive=500, nbatch=250, nsteps=50, dlogz=0.1,
                                          max_dead=300000)
    assert da.default_settings(100) == dict(nlive=2000, nbatch=1000, nsteps=300,
                                            dlogz=0.1, max_dead=1200000)
