"""Result.stop_reason and MaxDeadWarning, in both samplers.

A run whose dead-point buffer fills up must report stop_reason == "max_dead" and warn,
every time (not only the first time in a session); a converged run reports "dlogz".
"""

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import pytest

import nestde
from nestde import sampler

D = 2


def loglike(u):
    return -0.5 * jnp.sum(((u - 0.5) / 0.01) ** 2)


SAMPLERS = {"adaptive": nestde.make_sampler, "fixed": sampler.make_sampler}
SMALL: dict[str, Any] = dict(nlive=60, nbatch=30, nsteps=8)


@pytest.mark.parametrize("name", list(SAMPLERS))
def test_max_dead_every_run_warns(name):
    run = SAMPLERS[name](loglike, D, max_dead=120, **SMALL)  # room for 2 iterations
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")  # a plain session: shows a warning once
        results = [run(jax.random.key(seed)) for seed in (0, 1)]
    assert [r.stop_reason for r in results] == ["max_dead", "max_dead"]
    ours = [w for w in caught if issubclass(w.category, nestde.MaxDeadWarning)]
    assert len(ours) == 2
    assert SAMPLERS[name] is sampler.make_sampler or results[0].diag is not None
    merged = (sampler.merge if name == "fixed" else nestde.merge)(results)
    assert merged.stop_reason == "max_dead"


@pytest.mark.parametrize("name", list(SAMPLERS))
def test_converged_run_reports_dlogz(name):
    run = SAMPLERS[name](loglike, D, **SMALL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        res = run(jax.random.key(0))
    assert res.stop_reason == "dlogz"
    assert not [w for w in caught if issubclass(w.category, nestde.MaxDeadWarning)]


def test_ignore_filter_is_respected():
    run = sampler.make_sampler(loglike, D, max_dead=120, **SMALL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", nestde.MaxDeadWarning)
        res = run(jax.random.key(0))
    assert res.stop_reason == "max_dead"
    assert not [w for w in caught if issubclass(w.category, nestde.MaxDeadWarning)]
