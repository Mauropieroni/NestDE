"""hard_bench.score_chain's fair fields on exact samples presented as a sampler's
output (equal-weight points drawn from the exact site marginals): such a sampler
must score like its reference, and the older fields must not change."""

import jax.numpy as jnp
import numpy as np
import pytest

import hard_bench as hb
import hard_suite as hs

D, M = 10, 2000  # sites; equal-weight "dead points" (n = min(neff, 5000) = M)
# Over base seeds 0-9 the fair/reference ratios lie in 0.92-1.10 (all three distances).


@pytest.fixture(scope="module")
def chain():
    p = hs.rosenbrock_chain(D, grid=1000)  # coarser grid: the test stays fast
    grid = np.asarray(p.truth["marginal_grid"])
    marg = np.asarray(p.truth["marginals"])
    hcell, lim = grid[1] - grid[0], p.truth["lim"]
    rng = np.random.default_rng(0)
    x = np.stack(
        [
            grid[rng.choice(len(grid), M, p=marg[k] / marg[k].sum())]
            + (rng.random(M) - 0.5) * hcell
            for k in range(D)
        ],
        1,
    )
    u = jnp.asarray((x + lim) / (2 * lim))  # unit cube, as a sampler returns
    w = jnp.full(M, 1.0 / M)

    def score(**kw):
        neff = 1.0 / jnp.sum(w**2)
        return hb.score_chain(p, u, w, neff, np.random.default_rng(0), **kw)

    return score(nrep=0), score(nrep=10)


def test_old_fields_unchanged(chain):
    old, new = chain
    assert set(old) <= set(new)
    assert {k: new[k] for k in old} == old


def test_new_fields(chain):
    old, new = chain
    assert "h_fair" not in old  # nrep=0 adds nothing
    assert new["nrep_fair"] == 10 and 0 < new["unique_frac_fair"] < 1
    assert new["h_fair"] in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
    for q in ("kl", "kl_rev", "hellinger"):
        for s in ("fair", "ref"):
            lo, mid, hi = (new[f"{q}_mean_{s}{e}"] for e in ("_p05", "", "_p95"))
            assert 0 < lo <= mid <= hi
            assert len(new[f"{q}_site_{s}"]) == D
        assert len(new[f"{q}_site_ref_p95"]) == D
    for q in ("kl", "kl_rev"):
        assert len(new[f"{q}_usable_fair"]) == D


@pytest.mark.parametrize("q", ["hellinger", "kl", "kl_rev"])
def test_exact_samples_score_like_reference(chain, q):
    _, new = chain
    ratio = new[f"{q}_mean_fair"] / new[f"{q}_mean_ref"]
    assert 0.8 < ratio < 1.25, ratio
