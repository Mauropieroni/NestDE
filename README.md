# NestDE

Differential-evolution nested sampling in pure JAX: evidence, error bars and posterior samples from one
jitted `lax.while_loop`, with every generation of walkers updated in a single array operation (GPU friendly).

Nested sampling deletes the worst `nbatch` of `nlive` points each iteration and replaces them with new draws from
the prior restricted to `L > L*`.  The draws are made with differential-evolution moves: a clone of a surviving
point moves by `gamma * (x_a - x_b)` (difference of two other survivors, binomial crossover), and a move is kept
only if it stays in the prior and beats the likelihood threshold `L*`.  The nested-sampling constraint replaces
DE's "better than parent" selection.  See `src/denest/sampler.py` (line-by-line documentation) and `docs/DESIGN.md`.

## Install

    pip install -e ".[test]"          # jax + numpy (+ pytest, scipy)
    pip install -e ".[gpu]"           # optional: jax[cuda12]

## Use

```python
import jax
from denest import make_sampler, evidence, posterior

run = make_sampler(loglike, ndim, nlive=10 * ndim)   # loglike: one point of the unit cube -> scalar
res = run(jax.random.key(0))
logz, err = evidence(res, jax.random.key(1))          # error bar from sampling the volume shrinkage
x, ess = posterior(res, jax.random.key(2), nsamples=5000)
```

* `prior_transform=` maps the unit cube to your parameters; `nbatch=` sets the generation size (up to `nlive/2`);
  `nsteps=` the DE steps per walker.  `run.batched(keys)` runs independent runs in one `vmap`, `merge` combines
  them exactly.
* `denest.adaptive.make_sampler(..., adapt={"arms": "bandit"}, nsteps=3 * ndim)` is the tested default for
  correlated targets (adaptive step scale and crossover, `docs/ADAPTATION.md`).
* Use float64 (`jax.config.update("jax_enable_x64", True)`) for the evidence.
* `progress=True` shows a live bar while it runs (tqdm if installed: `pip install -e ".[progress]"`): iterations,
  log-volume, running logZ and the convergence gap, which must fall below `dlogz` for the run to end.
* The error bar from `evidence(res, key)` covers only the randomness of the volume shrinkage of an ideal run and is
  typically too small (measured seed spread / error bar: 1.2-1.3 where the evidence is right, up to ~4 with too few
  steps).  Use `evidence_runs(run.batched(keys))` for an empirical error from independent runs.

Examples: `examples/quickstart.py`, `examples/prior_transform_and_bandit.py`, `examples/multimodal_corner.py`.

## Layout

    src/denest/       sampler.py (fixed steps), adaptive.py (bandit over step scale / crossover)
    examples/         small runnable examples
    tests/            pytest suite with exact truths (`pytest`; `-m "not slow"` for the fast subset)
    benchmarks/       accuracy/speed benchmarks and comparisons (blackjax, emcee, PolyChord), hard test suite
    docs/             DESIGN.md (algorithm analysis), ADAPTATION.md (adaptive-step study)

## Tests

`pytest` runs the fast unit suite in `tests/` (deterministic input -> output checks on tiny
problems, about 15 s on CPU).  The slow statistical validation against exact truths (multi-seed,
analytic or quadrature references, documented `xfail` shortfalls) is run manually with
`pytest benchmarks/validation` (`-m "not slow"` for the faster subset).

## Benchmarks on CPU or GPU

    python benchmarks/run_all.py --hardware cpu      # or gpu; or edit HARDWARE at the top of the file
    python benchmarks/run_all.py --dry --hard        # print the commands only
    python benchmarks/compare_hardware.py            # CPU vs GPU table once both have run

Results go to `results/<hardware>/`, logs to `logs/<hardware>/`.  The comparisons need `matplotlib`, `emcee`,
`handley-lab/blackjax` (`pip install "git+https://github.com/handley-lab/blackjax"`) and optionally `pypolychord`.
The `--hard`, `--hard-blackjax` and `--scaleup` parts (d = 100) are off by default.

## Status and known limits

* Evidence and posterior agree with exact truths for d <= 20 and use about 2-4.5x fewer likelihood evaluations than
  blackjax nested slice sampling on CPU; GPU timings have not been measured.
* The evidence bias falls roughly as 1/nsteps.  The fixed default (2d+8 steps) is too small for d >~ 50 and fails at
  d = 100; the adaptive bandit at 3 steps per dimension passes at d = 20-50 (`docs/ADAPTATION.md`).
* Multimodal problems drift in mode weight (cloning), Rosenbrock chains at d >= 20 and egg-box peaks are not solved
  by any step adaptation.  Five default-setting shortfalls are recorded as `xfail` in `benchmarks/validation/test_validation.py`.
* Error bars are about 1.2-1.3x too small even where the evidence passes, and there is no in-run under-mixing
  alarm: compare two step counts or use `run.batched`.
