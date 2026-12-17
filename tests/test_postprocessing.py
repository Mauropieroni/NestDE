"""Unit tests of the post-processing functions on hand-built Results (no sampling)."""

import jax
import jax.numpy as jnp

from nestde import sampler as dn
from nestde.sampler import Result

KEY = jax.random.key(0)

# one compiled program per function and shape instead of dozens of eager op compiles
dlogx_and_logw = jax.jit(dn._dlogx_and_logw)
evidence = jax.jit(dn.evidence, static_argnames="nsim")
posterior = jax.jit(dn.posterior, static_argnames=("nsamples", "prior_transform"))
merge = jax.jit(dn.merge)


def result(u, logl, n, niter=1, nacc=0, neval=0):
    """A hand-built Result (u is a (M, d) array of unit-cube points)."""
    return Result(
        u=jnp.asarray(u, float),
        logl=jnp.asarray(logl, float),
        n=jnp.asarray(n),
        logz=jnp.nan,
        niter=jnp.asarray(niter),
        nacc=jnp.asarray(nacc),
        neval=jnp.asarray(neval),
    )


def many_points():
    """64 dead points with equal logl and n = 96, 95, ..., 33."""
    return result(jnp.zeros((64, 1)), jnp.zeros(64), jnp.arange(96, 32, -1))


# ------------------------------------------------------- _dlogx_and_logw
def test_dlogx_and_logw_hand_values():
    logl, n = jnp.array([0.0, 1.0, 2.0]), jnp.array([3, 2, 1])
    dlogx, logw = dlogx_and_logw(logl, n)
    assert jnp.allclose(dlogx, jnp.array([-1 / 3, -1 / 2, -1.0]))
    logx_prev = jnp.array([0.0, -1 / 3, -1 / 3 - 1 / 2])  # exclusive cumulative sum
    expected = (
        logl
        + logx_prev
        + jnp.log(1 - jnp.exp(-1 / jnp.array([3.0, 2.0, 1.0])))  # X_{j-1} - X_j
    )
    assert jnp.allclose(logw, expected, atol=1e-12)


def test_dlogx_and_logw_single_point_takes_all_remaining_volume():
    # one point alive: the volume shrinks by exp(-1); weight = L * (1 - exp(-1))
    dlogx, logw = dlogx_and_logw(jnp.array([2.0]), jnp.array([1]))
    assert jnp.allclose(dlogx, -1.0)
    assert jnp.allclose(logw, 2.0 + jnp.log(1 - jnp.exp(-1.0)))


# ------------------------------------------------------------- evidence
def test_evidence_mean_shrinkage_is_logsumexp_of_weights():
    res = result(jnp.zeros((3, 1)), [0.0, 1.0, 2.0], [3, 2, 1])
    logz, err = evidence(res)
    w = jnp.array(
        [
            0.0 + jnp.log(1 - jnp.exp(-1 / 3)),
            1.0 - 1 / 3 + jnp.log(1 - jnp.exp(-1 / 2)),
            2.0 - 5 / 6 + jnp.log(1 - jnp.exp(-1.0)),
        ]
    )
    assert jnp.allclose(logz, jnp.log(jnp.sum(jnp.exp(w))), atol=1e-12)
    assert jnp.isnan(err)  # no key: no volume-uncertainty estimate


def test_evidence_sampled_shrinkage_shapes_and_values():
    # 64 equal-logl points: the exponential noise of each width averages out, so the
    # sampled mean is close to the mean-shrinkage value
    res = many_points()
    exact, _ = evidence(res)
    logz, err = evidence(res, KEY, nsim=200)
    assert logz.shape == () and err.shape == ()
    assert abs(logz - exact) < 0.05
    assert 0.0 < err < 0.2  # spread of the evidence over the sampled volumes
    assert jnp.array_equal(logz, evidence(res, KEY, nsim=200)[0])  # fixed key


def test_evidence_error_shrinks_with_more_dead_points():
    few = result(jnp.zeros((4, 1)), jnp.zeros(4), [4, 3, 2, 1])
    many = many_points()
    assert evidence(few, KEY, 200)[1] > 3 * evidence(many, KEY, 200)[1]


# ------------------------------------------------------------ posterior
def test_posterior_single_dominant_point_and_transform():
    # the last point is e^100 times more likely than the others: it takes all weight
    res = result([[0.1], [0.5], [0.9]], [0.0, 0.0, 100.0], [3, 2, 1])
    x, ess = posterior(res, KEY, nsamples=50)
    assert x.shape == (50, 1)
    assert jnp.allclose(x, 0.9)
    assert jnp.allclose(ess, 1.0)  # effective sample size of a one-point posterior

    def pt(u):
        return 10.0 * u + 1.0

    y, _ = posterior(res, KEY, nsamples=50, prior_transform=pt)
    assert jnp.allclose(y, 10.0)  # transform applied to the resampled points


def test_posterior_equal_weights_ess_and_coverage():
    # equal logl, n = 4,3,2,1: all four weights are positive, so 1 < ESS <= 4
    res = result([[0.0], [1 / 3], [2 / 3], [1.0]], [0.0] * 4, [4, 3, 2, 1])
    x, ess = posterior(res, KEY, nsamples=400)
    assert 1.0 < ess <= 4.0
    assert set(map(float, jnp.unique(x))) <= {0.0, 1 / 3, 2 / 3, 1.0}
    assert x.shape == (400, 1)


def test_posterior_systematic_resampling_matches_weights_exactly():
    # equal logl, n = [2, 1]: weights (1 - e^-1/2) and e^-1/2 (1 - e^-1)
    res = result([[0.25], [0.75]], [0.0, 0.0], [2, 1])
    w0 = 1 - jnp.exp(-0.5)
    w1 = jnp.exp(-0.5) * (1 - jnp.exp(-1.0))
    frac0 = w0 / (w0 + w1)
    x, _ = posterior(res, KEY, nsamples=1000)
    # systematic resampling is stratified: the count is exact to within one sample
    assert abs(float(jnp.mean(x[:, 0] == 0.25)) - float(frac0)) <= 1 / 1000 + 1e-12


# ---------------------------------------------------------------- merge
def test_merge_two_runs_counts_and_order():
    a = result([[1.0], [3.0]], [1.0, 3.0], [2, 1], niter=2, nacc=5, neval=10)
    b = result([[2.0], [4.0]], [2.0, 4.0], [2, 1], niter=3, nacc=7, neval=20)
    m = merge([a, b])
    assert jnp.array_equal(m.logl, jnp.array([1.0, 2.0, 3.0, 4.0]))
    assert jnp.array_equal(m.n, jnp.array([4, 3, 2, 1]))
    assert jnp.array_equal(m.u[:, 0], m.logl)  # points travel with their logl
    assert (int(m.niter), int(m.nacc), int(m.neval)) == (5, 12, 30)
    assert jnp.isnan(m.logz)  # the online evidence of a single run no longer applies


def test_merge_three_runs_of_different_length():
    a = result([[1.0], [3.0]], [1.0, 3.0], [2, 1])
    b = result([[2.0], [4.0]], [2.0, 4.0], [2, 1])
    c = result([[0.5], [2.5], [3.5]], [0.5, 2.5, 3.5], [3, 2, 1])
    m = merge([a, b, c])
    assert jnp.array_equal(m.logl, jnp.array([0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0]))
    # alive points per level = sum over runs of n at their first death >= level
    assert jnp.array_equal(m.n, jnp.array([7, 6, 5, 4, 3, 2, 1]))
    assert jnp.array_equal(m.u[:, 0], m.logl)


def test_merge_of_one_run_is_identity():
    a = result([[1.0], [3.0]], [1.0, 3.0], [2, 1])
    m = merge([a])
    assert jnp.array_equal(m.logl, a.logl) and jnp.array_equal(m.n, a.n)


def test_merged_weights_use_the_pooled_live_count():
    # two runs of one point each behave like one run of two points with n = 2, 1
    a = result([[0.0]], [1.0], [1])
    b = result([[0.0]], [2.0], [1])
    m = merge([a, b])
    assert jnp.array_equal(m.n, jnp.array([2, 1]))
    _, logw = dlogx_and_logw(m.logl, m.n)
    assert jnp.allclose(logw[0], 1.0 + jnp.log(1 - jnp.exp(-0.5)))
    assert jnp.allclose(logw[1], 2.0 - 0.5 + jnp.log(1 - jnp.exp(-1.0)))


# ------------------------------------------------------- evidence_runs
def shifted_runs(shifts):
    """Runs with identical points but logl shifted by `shift`: logZ shifts by it."""
    logl, n = jnp.array([0.0, 1.0, 2.0]), jnp.array([3, 2, 1])
    return [result(jnp.zeros((3, 1)), logl + s, n) for s in shifts]


def test_evidence_runs_mean_and_spread_without_key():
    runs = shifted_runs([0.0, 1.0, 2.0])
    base = dn.evidence(runs[0])[0]
    logz, err_between, err_within, ratio = dn.evidence_runs(runs)
    assert jnp.allclose(logz, base + 1.0)  # mean of the shifts
    assert jnp.allclose(
        err_between, 1.0 / jnp.sqrt(3.0)
    )  # std([0,1,2], ddof=1) / sqrt(3)
    assert jnp.isnan(err_within) and jnp.isnan(ratio)  # no key: no within-run error


def test_evidence_runs_ratio_compares_spread_with_run_error_bars():
    # identical runs differ only by the shrinkage simulation noise (err / sqrt(nsim))
    same = shifted_runs([0.0, 0.0, 0.0])
    _, _, err_within, ratio = dn.evidence_runs(same, KEY, 50)
    assert err_within > 0 and ratio < 0.6
    spread = shifted_runs([0.0, 5.0])  # spread far above the within-run error bar
    assert dn.evidence_runs(spread, KEY, 50)[3] > 1.0
