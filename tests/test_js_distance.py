"""The Jensen-Shannon distance of benchmarks/problems.py (Appendix B of the paper):
D_JS^2 = KL(p || m) / 2 + KL(q || m) / 2, m = (p + q) / 2, base-2 logarithms."""

import numpy as np
import pytest

import problems as pb


def test_known_values():
    assert pb.js_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert pb.js_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)  # no overlap
    # p = (1, 0), q = (1/2, 1/2), m = (3/4, 1/4):
    # KL(p || m) = log2(4/3), KL(q || m) = (log2(2/3) + 1) / 2
    v = 0.5 * np.log2(4 / 3) + 0.25 * (np.log2(2 / 3) + 1.0)
    assert pb.js_distance([1.0, 0.0], [0.5, 0.5]) == pytest.approx(np.sqrt(v),
                                                                   rel=1e-12)


def test_properties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.random(50) * (rng.random(50) < 0.7)
        q = rng.random(50) * (rng.random(50) < 0.7)
        p[0] = q[1] = 1.0  # neither is empty
        v = pb.js_distance(p, q)
        assert 0.0 <= v <= 1.0
        assert v == pytest.approx(pb.js_distance(q, p), rel=1e-12)  # symmetric
        # counts or probabilities
        assert v == pytest.approx(pb.js_distance(7 * p, q), rel=1e-12)
        # natural-log form, rescaled to base 2
        P, Q = p / p.sum(), q / q.sum()
        M = 0.5 * (P + Q)
        kl = [np.sum(a[a > 0] * np.log(a[a > 0] / M[a > 0])) for a in (P, Q)]
        assert v == pytest.approx(np.sqrt(0.5 * sum(kl) / np.log(2)), rel=1e-10)


def test_exact_samples_score_like_reference():
    # exact points scored as a run: the distance is of the size of its exact-sample
    # reference
    prob = pb.get("gauss", 5)
    metric = pb.make_metric(prob, prob["sample"](200_000, np.random.default_rng(777)))
    x = prob["sample"](20_000, np.random.default_rng(1))
    refs = [metric(prob["sample"](20_000, np.random.default_rng(100 + r)))
            for r in range(10)]
    assert 0.0 < metric(x) < 0.1
    assert 0.5 < metric(x) / np.median(refs) < 2.0
    # a shifted sample is far from the exact one
    assert metric(x + 0.05) > 5 * np.median(refs)
