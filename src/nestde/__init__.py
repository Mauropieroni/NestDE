"""NestDE: nested sampling with differential-evolution moves, in JAX.

NestDE implements NS-ADE, the algorithm of the paper "Batched nested sampling with
adaptive differential-evolution moves" (Alvey, Cecchini and Pieroni).

`make_sampler`, `default_settings`, `evidence`, `posterior`, `merge`, `Result`: the
default sampler, with the adaptive moves (`nestde.adaptive`).  `evidence_runs`: ln Z and
an empirical error from independent runs.  `nestde.sampler`: the fixed moves.
"""

from . import adaptive, sampler
from .adaptive import Result, default_settings, evidence, make_sampler, merge, posterior
from .sampler import MaxDeadWarning, evidence_runs

__all__ = [
    "make_sampler",
    "default_settings",
    "evidence",
    "evidence_runs",
    "posterior",
    "merge",
    "Result",
    "MaxDeadWarning",
    "sampler",
    "adaptive",
]
__version__ = "1.0.0"
