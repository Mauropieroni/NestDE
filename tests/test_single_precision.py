"""Adaptive moves in single precision on a narrow target, in every iteration.

The scale l^2 must stay positive and the probabilities of the combinations finite.
The suite runs in double precision (conftest.py): the run uses a separate CPU process.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SCRIPT = """
import json
import jax
import jax.numpy as jnp
import numpy as np
import nestde

assert not jax.config.jax_enable_x64


def loglike(u):  # Gaussian of width 1e-4 in the unit square
    return -0.5 * jnp.sum(((u - 0.5) / 1e-4) ** 2)


res = nestde.make_sampler(loglike, 2)(jax.random.key(0))
logz, err = nestde.evidence(res, jax.random.key(1))
ref2, p = np.asarray(res.diag["ref2"]), np.asarray(res.diag["p"])
print(json.dumps(dict(dtype=str(res.u.dtype), niter=int(res.niter), ref2=ref2.tolist(),
                      p_finite=bool(np.isfinite(p).all()), logz=float(logz),
                      err=float(err), stop_reason=res.stop_reason)))
"""


def run_single_precision():
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="0")
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_adaptive_moves_single_precision_narrow_target():
    r = run_single_precision()
    assert r["dtype"] == "float32"
    assert r["niter"] > 10 and r["stop_reason"] == "dlogz"
    assert all(v > 1e-30 for v in r["ref2"]), r["ref2"]  # never at the floor
    assert r["p_finite"]
    # exact ln Z = ln(2 pi 1e-8) for this likelihood (no normalization), about -16.583
    assert abs(r["logz"] - (-16.5828)) < 5 * r["err"]
