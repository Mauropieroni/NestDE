"""Segmented dead-point storage (`segment=G`) in nestde.adaptive.

With the same seed, a run with segments must be bit-identical to the run without:
dead points, likelihoods, n_j, ln Z and its error from `evidence`, posterior samples and
the counters (the online ln Z diagnostic agrees to 1e-12).
Problems: Gaussian d=10, 64-mode mixture d=5, Rosenbrock chain d=10 (small N to keep
the test fast), with G = 7 so that the run length is not a multiple of G.
"""

from typing import Any

import jax
import numpy as np
import pytest

import cases
import hard_suite as hs
from nestde import adaptive as da

pytestmark = pytest.mark.filterwarnings("ignore:under-mixing diagnostics")

PROBLEMS = {
    "gauss10": (lambda: cases.gaussian(10).loglike, 10),
    "mix64_d5": (lambda: hs.mixture(d=5).loglike, 5),
    "chain10": (lambda: hs.rosenbrock_chain(d=10, grid=300).loglike, 10),
}


@pytest.mark.parametrize("name", list(PROBLEMS))
def test_segment_bit_identical(name):
    make_ll, d = PROBLEMS[name]
    ll = make_ll()
    kw: dict[str, Any] = dict(nlive=120, nbatch=60, nsteps=12, max_dead=200 * 120)
    key = jax.random.key(3)
    ref = da.make_sampler(ll, d, **kw)(key)
    seg = da.make_sampler(ll, d, segment=7, **kw)(key)
    assert int(ref.niter) % 7 != 0 or int(ref.niter) > 7  # several segments
    for f in ("u", "logl", "n"):
        assert np.array_equal(np.asarray(getattr(ref, f)),
                              np.asarray(getattr(seg, f))), f
    # online ln Z (a running diagnostic): the final flush is a separate XLA program in
    # segment mode, so its last bits may differ by summation order (seen on CPU)
    assert abs(float(ref.logz) - float(seg.logz)) < 1e-12
    assert (ref.nacc, ref.neval, int(ref.niter)) == (seg.nacc, seg.neval,
                                                     int(seg.niter))
    ka, kb = jax.random.key(4), jax.random.key(5)
    assert [float(v) for v in da.evidence(ref, ka)] == [float(v) for v in
                                                        da.evidence(seg, ka)]
    xa, essa = da.posterior(ref, kb, nsamples=500)
    xb, essb = da.posterior(seg, kb, nsamples=500)
    assert np.array_equal(np.asarray(xa), np.asarray(xb)) and float(essa) == float(essb)


def test_counters_are_exact_python_ints():
    ll, d = cases.gaussian(3).loglike, 3
    res = da.make_sampler(ll, d, nlive=60, nbatch=30, nsteps=8)(jax.random.key(0))
    assert isinstance(res.nacc, int) and isinstance(res.neval, int)
    assert res.neval == int(res.niter) * 30 * 8
    assert 0 < res.nacc <= res.neval
