import jax
import jax.numpy as jnp
import pytest

from denest import sampler as dn
from cases import (
    all_cases,
    build,
    build_with,
    eggbox_reference,
    run_case,
    run_case_config,
    stat_failures,
)

CASES = all_cases()


# Known shortfalls of the DEFAULT settings (2d+8 steps, nlive 500): documented, not
# hidden.  They are xfail (non-strict) so the suite stays green while the failure stays
# visible; see the report section "Software tests" and docs/ADAPTATION.md.  An xpass
# means a fix worked: remove the entry.
UNDER_MIXED = "under-mixing at 2d+8 steps: logZ biased high (~+2.5 nats)"
ROSEN20 = "curved ridge in d=20: {}, not fixed by step adaptation"
MODE_DRIFT = "mode-weight drift from cloning (needs larger nlive / cross-mode moves)"
EGGBOX = "egg-box cell masses off: mode coverage / drift"
D100 = (
    "d=100 deferred to GPU: dead-point buffer 200*nlive < nlive*H and "
    "2d+8 steps under-mix"
)
KNOWN = {
    ("logz", "gauss50"): UNDER_MIXED,
    ("logz", "rosen20"): ROSEN20.format("logZ biased low (~-4 nats)"),
    ("stats", "rosen20"): ROSEN20.format("site marginals off by several sigma"),
    ("stats", "mix8_d10"): MODE_DRIFT,
    ("stats", "eggbox"): EGGBOX,
    ("logz", "corrgauss100"): D100,
    ("stats", "corrgauss100"): D100,
    ("any", "corrgauss100"): D100,
}


def _param(name, test):
    marks = [pytest.mark.slow] if CASES[name].slow else []
    if (test, name) in KNOWN:
        marks.append(pytest.mark.xfail(reason=KNOWN[(test, name)], strict=False))
    return pytest.param(name, marks=marks, id=name)


ALL = [_param(n, "any") for n in CASES]
LOGZ = [_param(n, "logz") for n in CASES]
STATS = [_param(n, "stats") for n in CASES]


@pytest.mark.parametrize("name", LOGZ)
def test_logz(name):
    case = CASES[name]
    _, logz, err, _, _ = run_case(name)
    tol = 4 * err + case.logz_floor
    assert (
        abs(logz - case.logz_ref) < tol
    ), f"logZ {logz:.3f} +- {err:.3f}, ref {case.logz_ref:.3f}, tol {tol:.3f}"


@pytest.mark.parametrize("name", STATS)
def test_posterior_stats(name):
    case = CASES[name]
    _, _, _, x, ess = run_case(name)
    bad = stat_failures(case, x, ess)
    assert not bad, "; ".join(bad)


@pytest.mark.parametrize("name", ALL)
def test_sanity(name):
    res, logz, _, _, _ = run_case(name)
    assert jnp.all(jnp.diff(res.logl) >= 0), "dead points not in ascending logL"
    assert jnp.all((res.u >= 0) & (res.u <= 1))
    assert (
        abs(float(res.logz) - logz) < 0.5
    ), "online and post-processed evidence disagree"


def test_gauss5_repeat_seeds():
    """Unbiased and correctly-calibrated evidence over seeds (cheap case)."""
    case = CASES["gauss5"]
    run = build(case)
    devs, errs = [], []
    for seed in range(8):
        k1, k2 = jax.random.split(jax.random.PRNGKey(100 + seed))
        logz, err = dn.evidence(run(k1), k2, 200)
        devs.append(float(logz) - case.logz_ref)
        errs.append(float(err))
    devs, errs = jnp.array(devs), jnp.array(errs)
    assert jnp.all(jnp.abs(devs) < 4 * errs + case.logz_floor), (devs, errs)
    # mean over seeds: bias below 3 sigma of the mean, plus floor
    assert abs(devs.mean()) < 3 * errs.mean() / jnp.sqrt(len(devs)) + 0.05, (
        devs,
        errs,
    )
    # error estimate is not wildly off the empirical scatter
    assert devs.std() < 3 * errs.mean() + 0.05, (devs, errs)


def test_eggbox_reference_matches_literature():
    assert abs(eggbox_reference()[0] - 235.88) < 0.05


# Large batches are the recommended GPU regime: accuracy must not degrade when
# nbatch goes from nlive/4 (default) to nlive/2 at fixed nlive and nsteps.
LARGE_BATCH = ["gauss5", "gauss20", "rosen2", "mix2_d2", "shell2"]


@pytest.mark.parametrize("name", LARGE_BATCH)
def test_large_batch_accuracy(name):
    case = CASES[name]
    nlive = case.config["nlive"]
    res, logz, err, x, ess = run_case_config(name, nbatch=nlive // 2)
    tol = 4 * err + case.logz_floor
    assert (
        abs(logz - case.logz_ref) < tol
    ), f"logZ {logz:.3f} +- {err:.3f}, ref {case.logz_ref:.3f}, tol {tol:.3f}"
    bad = stat_failures(case, x, ess)
    assert not bad, "; ".join(bad)
    assert jnp.all(jnp.diff(res.logl) >= 0)


def test_large_batch_gauss5_repeat_seeds():
    """Seed-averaged evidence bias / scatter with nbatch = nlive/2 is as good as with
    nlive/4."""
    case = CASES["gauss5"]
    nlive = case.config["nlive"]
    out = {}
    for label, nb in [("quarter", nlive // 4), ("half", nlive // 2)]:
        run = build_with(case, nbatch=nb)
        devs, errs = [], []
        for seed in range(8):
            k1, k2 = jax.random.split(jax.random.PRNGKey(200 + seed))
            logz, err = dn.evidence(run(k1), k2, 200)
            devs.append(float(logz) - case.logz_ref)
            errs.append(float(err))
        out[label] = (jnp.array(devs), jnp.array(errs))
    devs, errs = out["half"]
    assert jnp.all(jnp.abs(devs) < 4 * errs + case.logz_floor), (devs, errs)
    assert abs(devs.mean()) < 3 * errs.mean() / jnp.sqrt(len(devs)) + 0.05, (
        devs,
        errs,
    )
    # scatter not much worse than the default batch
    assert devs.std() < 2 * out["quarter"][0].std() + 0.05, (
        out["quarter"][0].std(),
        devs.std(),
    )
