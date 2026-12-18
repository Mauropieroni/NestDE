# NestDE

[![arXiv](https://img.shields.io/badge/arXiv-2612.27379-b31b1b.svg)](https://arxiv.org/abs/2612.27379)

NestDE is a nested sampler for Bayesian evidence and posterior estimation, written in JAX (Python package `nestde`). It implements NS-ADE, the algorithm of the paper ["Batched nested sampling with adaptive differential-evolution moves"](https://arxiv.org/abs/2612.27379): new live points are drawn with differential-evolution (DE) moves, in which a copy of a surviving live point moves along the difference between two other live points, so that the moves follow the scale and the correlations of the posterior without a covariance matrix. Each iteration replaces a batch of K of the N live points and moves all K points with one array operation and one batched likelihood call, so that a run is a single compiled loop that runs well on GPUs. The user provides the log-likelihood of one point as a JAX function and, optionally, a prior transform.

![One NS-ADE iteration after another](assets/animations/nestde_iteration.gif)

*How NS-ADE works, illustration with N = 40 live points on a two-dimensional correlated Gaussian (a real run): the K = 20 lowest points are removed and set the new threshold L\*, the survivors are split at random into clones and donors, and new points copied from clones move with differential-evolution steps; on the right, ln X and the running ln Z.*

## Installation

NestDE needs Python 3.11 or later and JAX. From a clone of the repository:

```bash
git clone https://github.com/Mauropieroni/NestDE.git
cd NestDE
pip install -e .              # CPU
pip install -e ".[gpu]"       # NVIDIA GPU (installs jax[cuda12])
```

Optional extras: `.[progress]` (progress bar with `tqdm`), `.[test]` (`pytest`), `.[notebooks]` (`matplotlib`, `scipy`, `jupyter`, for the notebooks), and `.[compare]` and `.[compare-aw]` (the other samplers of the comparisons of the paper; see "Comparison with other samplers"). NestDE itself and its tests need only JAX.

## Minimal example

```python
import jax

jax.config.update("jax_enable_x64", True)  # double precision, as in the paper
import jax.numpy as jnp

import nestde

ndim = 5


def loglike(x):  # one point in parameter space, shape (ndim,)
    return -0.5 * jnp.sum((x / 0.1) ** 2) - ndim * jnp.log(0.1 * jnp.sqrt(2 * jnp.pi))


def prior_transform(u):  # unit hypercube -> uniform prior on [-1, 1]^ndim
    return 2.0 * u - 1.0


run = nestde.make_sampler(loglike, ndim, prior_transform=prior_transform)
res = run(jax.random.key(0))
logz, err = nestde.evidence(res, jax.random.key(1))
x, ess = nestde.posterior(res, jax.random.key(2), prior_transform=prior_transform)
print(f"ln Z = {logz:.2f} +/- {err:.2f} (exact {-ndim * jnp.log(2.0):.2f})")
print(f"posterior std of x_1 = {x[:, 0].std():.3f} (exact 0.100), {res.neval} evaluations")
```

This prints `ln Z = -3.64 +/- 0.15 (exact -3.47)` and `posterior std of x_1 = 0.098 (exact 0.100), 225000 evaluations` (with JAX 0.11.2, on CPU and GPU). The likelihood receives one point; NestDE evaluates it on many points at once with `jax.vmap`. `res` holds the dead points (`res.u` in the unit hypercube, `res.logl`, and `res.n`, the number of live points when each point was removed) and `res.stop_reason`, `evidence` returns ln Z and its error, and `posterior` returns equally weighted samples and their effective sample size.

## Default settings and main parameters

`nestde.make_sampler` uses the adaptive moves, with the settings of `nestde.default_settings(ndim)`, which are those used for all the benchmarks of the paper:

| parameter | meaning | default |
|---|---|---|
| `nlive` | number of live points N | max(500, 20d) |
| `nbatch` | batch size K, the points replaced per iteration | N/2 |
| `nsteps` | DE steps per new point | max(3d, 50) |
| `dlogz` | stop when the live points can add less than this to ln Z | 0.1 |
| `max_dead` | size of the buffer of dead points | 600 N |

A run stops when the evidence criterion is met (`res.stop_reason == "dlogz"`) or when the buffer of dead points is full (`res.stop_reason == "max_dead"`). In the second case ln Z is only a lower bound: every such run issues a `nestde.MaxDeadWarning`, and the run should be repeated with a larger `max_dead`. To silence the warning, use `warnings.simplefilter("ignore", nestde.MaxDeadWarning)`.

Here d is the number of dimensions (Eq. (19) of the paper). The number of steps `nsteps` is the main parameter: each iteration costs K nsteps likelihood evaluations, and too few steps bias the evidence beyond its error bar. The adaptive moves choose the scale of each move and the fraction of coordinates that move among 24 combinations, with probabilities updated after each iteration from how far the accepted moves travel (Sec. III C); the options of the adaptation are in `nestde.adaptive.DEFAULT_ADAPT`.

## Fixed moves

`nestde.sampler.make_sampler` provides the fixed moves: crossover rate 0.9 and a scale drawn at random over a fixed range (Sec. III B). On long, curved ridges such as the Rosenbrock chain they reach the same accuracy as the adaptive moves and are faster, but they need many more steps; for the 100-dimensional Rosenbrock chain of the paper (Fig. 6):

```python
from nestde import sampler

N, d = 2000, 100
run = sampler.make_sampler(loglike, d, nlive=N, nbatch=N // 2, nsteps=800 * d, max_dead=800 * (N // 2) + N, segment=500)
```

The fixed moves have their own defaults (N = 500, K = N/4, nsteps = 2d + 8, max_dead = 200 N), which are not the settings of the paper: pass `nlive`, `nbatch` and `nsteps` explicitly. `evidence`, `posterior` and `merge` work on the output of both samplers.

## Several runs, merging and memory

- `run.batched(keys)` runs several independent runs in one compiled call, e.g. `results = run.batched(jax.random.split(jax.random.key(0), 4))`.
- `nestde.merge(results)` combines independent runs into one run with more live points (Sec. II B).
- `nestde.evidence_runs(results, key)` returns the mean ln Z of independent runs and an error from their scatter.
- `segment=G` copies the dead points to the host (CPU) memory every G iterations, so that the GPU memory no longer grows with the length of the run; the results are identical. `run.batched` does not use it.
- `progress=True` shows the progress of a run (with `tqdm` if it is installed).

## Optional moves

Two optional moves, described in Sec. III D of the paper, are off by default:

- `clustering=True` (both samplers): at each iteration the survivors are grouped into clusters, the connected parts of the region L > L*; DE moves take their donors from the point's cluster or from all survivors, and the gamma = 1 jumps become translations or affine maps from one cluster onto another. It keeps the share of live points in each mode in line with its volume when there are a few well-separated modes, at the cost of extra likelihood calls and run time. See `benchmarks/cluster_jumps.py`.
- `blocks` (and `oversample`) of `nestde.sampler.make_sampler`: Gibbs blocking, parameter blocks updated one at a time in a fixed cyclic order, e.g. `blocks=[[0, 1], [2], [3, 4, 5]]` for d = 6. It helps when the blocks are nearly independent; blocks that miss the correlations of the target can bias the results.

## Experimental options

The following options are experimental and were not used for the results of the paper; they are off by default:

- in `adapt` (see `nestde.adaptive.DEFAULT_ADAPT`): `steps=True` (number of steps adapted during the run), the variants `arms="rm"`, `"rm_cr"`, `"fixed"` and `"anneal"`, `local=True` and `jitter`;
- `gamma_mode="vector"` of `nestde.sampler.make_sampler` (an independent scale for each coordinate);
- `region_lo` and `region_hi` of `nestde.sampler.make_sampler` (a run restricted to a sub-box of the hypercube).

The diagnostics in `Result.diag` of the adaptive sampler (acceptance, ranks of the new points, and so on) describe the run, but they are not a convergence test: see "Checking convergence".

## Precision

NestDE runs in the precision of JAX, single precision (float32) by default; the package never changes it. The paper uses double precision (float64), except for Fig. 6. To use it, set `JAX_ENABLE_X64=1` or call `jax.config.update("jax_enable_x64", True)` at the start of the script, before creating any array.

On the GPU, single precision is 8 to 13 times faster at d = 100, and it agrees with double precision on most of the benchmark problems of the paper. Use double precision to confirm final results.

On NVIDIA GPUs, JAX computes single-precision matrix products in TF32 by default (about three significant digits). The moves of NestDE do not depend on it, but a likelihood with matrix products does: `jax.config.update("jax_default_matmul_precision", "highest")` computes them in full single precision.

The modules in `benchmarks/` enable double precision when imported, unless `JAX_ENABLE_X64` is set: start Python with `JAX_ENABLE_X64=0` to run them in single precision. The exact references are computed in double precision in any case.

## Checking convergence

The error bar returned by `evidence` comes from simulating the random shrinkage of the prior volume; it assumes that every new point is an independent draw from the constrained prior. If `nsteps` is too small, the new points remain correlated with their parents and the evidence can be biased by more than its error bar. To check a result, rerun with more steps (e.g. twice `nsteps`), more live points and other seeds, and verify that ln Z and the posterior do not change beyond their errors. For multimodal targets, the mode weights carry a statistical error that decreases with N, and more steps also improve them.

## Notebooks

The notebooks in [`notebooks/`](notebooks/) reproduce the benchmarks of the paper with its settings (seeds, precision, N and number of steps). The repository contains no data files: the notebooks compute everything, including the exact references. Run times on the NVIDIA RTX PRO 500 Blackwell GPU of the paper:

- [`01_quickstart_and_lowd.ipynb`](notebooks/01_quickstart_and_lowd.ipynb): the minimal example and the low-dimensional problems (Table IV and Fig. 3), double precision; about 3 minutes (shipped with its outputs).
- [`02_scaling_and_runtime.ipynb`](notebooks/02_scaling_and_runtime.ipynb): accuracy against the dimension and throughput on GPU and CPU (Table I, Figs. 4 and 5), double precision; about 1.5 hours (estimated; shipped without outputs).
- [`03_rosenbrock_chain_100d.ipynb`](notebooks/03_rosenbrock_chain_100d.ipynb): the 100-dimensional Rosenbrock chain with the fixed moves, N = 2000, nsteps = 800d, four seeds, single precision (Fig. 6(b) and the matching points of Fig. 6(a)); about 1.7 hours (estimated; shipped without outputs).

![Live points and posterior during the runs](assets/animations/nestde_live_points.gif)

*Live points and posterior after each iteration for the four two-dimensional problems of Fig. 3 (default settings; black lines: exact posterior; at the end, the live points are more concentrated than the posterior, which is given by the weighted dead points).*

The benchmark problems, their exact references and the posterior distance are in [`benchmarks/problems.py`](benchmarks/problems.py). The distance is the Jensen-Shannon distance D_JS of Appendix B (base-2 logarithms, 0 ≤ D_JS ≤ 1), compared with its reference D_JS,ref from exact samples with the same repeats. A problem passes when |ΔlnZ| ≤ 2.5 σ_lnZ (means over the seeds) and the median D_JS/D_JS,ref is at most 1.5.

## Comparison with other samplers

The scripts of the comparisons of the paper (Appendix C, Tables V and VI; Appendix D, Table VII and Fig. 8) are in `benchmarks/`; the other samplers are optional dependencies, not needed by NestDE or its tests. `python benchmarks/comparison.py plan` prints the commands of all runs with the settings of the paper, `comparison.py score` computes ΔlnZ and D_JS/D_JS,ref of the saved runs, and `comparison.py summary` prints the tables. The runs are made by:

- `run_nestde.py`: NS-ADE (also with clustering, and with the moves of NS-AW);
- `run_blackjax.py`: NSS (blackjax 1.6.2, p = d slice steps per new point; extra `compare`) and NS-AW (`n_accept = 60`; extra `compare-aw`, in a separate environment, plus a clone of the NS-AW kernel given with `--kernel-dir`);
- `run_bilby.py`: bilby's acceptance walk on the CPU (extra `compare-aw`);
- `compare.py`: dynesty, UltraNest and PolyChord, and NS-ADE on the CPU (extra `compare`).

The repository contains no results of these runs: the numbers are in the paper.

## Repository layout

```
src/nestde/    the package: adaptive.py (default sampler, adaptive moves), sampler.py (fixed moves), progress.py
notebooks/     notebooks that reproduce the benchmarks of the paper (no data files: they compute everything)
examples/      short scripts
benchmarks/    problems.py and hard_suite.py (benchmark problems, exact references, D_JS scores),
               hard_bench.py (further diagnostics), comparison.py, run_nestde.py, run_blackjax.py,
               run_bilby.py and compare.py (comparisons of the paper), cluster_jumps.py (test of
               the clustering), validation/ (statistical tests)
tests/         unit tests
assets/        README animations (assets/animations/make_animations.py regenerates them)
```

## Tests

`pytest` runs the unit tests in `tests/` (about 2 minutes). The statistical validation against exact results is run with `pytest benchmarks/validation` (add `-m "not slow"` for the faster subset).

## How to cite

The method and the benchmarks are described in the paper "Batched nested sampling with adaptive differential-evolution moves" ([arXiv:2612.27379](https://arxiv.org/abs/2612.27379)) by James Alvey, Chiara Cecchini and Mauro Pieroni. If you use NestDE, please cite:

```bibtex
@article{Alvey:2026wpg,
    author = "Alvey, James and Cecchini, Chiara and Pieroni, Mauro",
    title = "{Batched nested sampling with adaptive differential-evolution moves}",
    eprint = "2612.27379",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    month = "12",
    year = "2026"
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

NestDE is distributed under the MIT license: see [`LICENSE`](LICENSE).
