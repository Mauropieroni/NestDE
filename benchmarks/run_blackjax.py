#!/usr/bin/env python
"""NS-AW and NSS runs of the paper's comparisons (Appendices C and D), on the GPU.

    python benchmarks/run_blackjax.py aw  PROB D a<n> SEEDS --kernel-dir DIR [--out DIR]
    python benchmarks/run_blackjax.py nss PROB D p<m> SEEDS [--out DIR]

aw  : NS-AW, the GPU acceptance walk, with n_accept = n target accepted steps per walk
      and maxmcmc = 5000.  Kernel: github.com/mrosep/blackjax_ns_gw at commit 74b6609
      (src/custom_kernels/acceptance_walk_improved.py, walks of num_walks proposals), on
      the blackjax fork github.com/handley-lab/blackjax at commit dedbf11.  It needs its
      own environment (extra "compare-aw"); --kernel-dir (or NSAW_KERNEL_DIR) is the
      src/ folder of a clone of blackjax_ns_gw.  The paper's recommended setting is
      a60; the matched budgets of Appendix D are a<round(b r)>,
      r = round(max(3d, 50) / 5).
nss : NSS, blackjax 1.6.2 nested slice sampling with m inner slice steps per new point
      (extra "compare").  The paper's recommended setting is p = d (p<d>); Appendix D
      also uses p<5d> and the matched budgets p<round(b r)>.

Common settings (as NS-ADE): N = max(500, 20 d), K = N/2 points replaced per iteration,
double precision, stop when ln(Z + Z_live) - ln Z < 0.1 with Z_live = mean(L_live) X, at
most 600 N dead points, 30-minute cap.  The loop runs in jitted chunks; compilation is
done ahead of time and reported separately.  Evidence and error: blackjax.ns.utils
log_weights, 200 simulations of the shrinkage (key 1000 + seed).  Posterior: mean
log-weights, 20000 points by systematic resampling with key(2000 + seed), as NS-ADE.
Calls: NS-AW counts all proposals (`proposals`, the x axis of Fig. 8) and the in-cube
likelihood calls (`neval`); NSS counts expansions + 2 + shrinks per slice.
Output: <out>/<prob>_d<d>_<config>_s<seed>.npz as run_nestde.py (default out:
results/comparison/<aw|nss>); score with `python benchmarks/comparison.py score <out>`.
"""

import json
import os
import sys
import time
from typing import Any
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NPOST, CAP, CHUNK, MAXMCMC = 20_000, 1800.0, 16, 5000


def build(family, config, prob, d, N, K, kernel_dir):
    """-> (init, chunk, live_of, meta, max_iter) of one sampler."""
    import jax
    import jax.numpy as jnp

    ll = prob["loglike"]
    if family == "aw":
        sys.path.insert(0, str(kernel_dir))
        import custom_kernels as ck
        from custom_kernels.unit_cube_wrappers import (create_unit_cube_stepper,
                                                       unit_cube_logprior)

        na = int(config[1:])
        algo = ck.acceptance_walk_sampler(
            logprior_fn=unit_cube_logprior, loglikelihood_fn=ll, nlive=N, n_target=na,
            max_mcmc=MAXMCMC, num_delete=K, stepper_fn=create_unit_cube_stepper(False))
        meta = dict(kernel="blackjax_ns_gw acceptance_walk_improved.py", n_accept=na,
                    maxmcmc=MAXMCMC, kernel_commit=_git(kernel_dir))

        def logz_of(s):
            return s.logZ, s.logZ_live

        def stats(s_before, info):
            ii = info.inner_kernel_info
            f64 = jnp.float64
            return jnp.stack([s_before.inner_kernel_params.num_walks.astype(f64),
                              jnp.sum(ii.n_accept).astype(f64),
                              jnp.sum(ii.n_likelihood_evals).astype(f64),
                              jnp.sum(ii.total_proposals).astype(f64),
                              jnp.sum(ii.total_proposals >= MAXMCMC).astype(f64)])

        def dead_of(info):
            return info.particles, info.loglikelihood, info.loglikelihood_birth

        def live_of(s):
            return s.particles, s.loglikelihood, s.loglikelihood_birth
    else:
        import blackjax

        p = int(config[1:])

        def logprior(u):
            return jnp.where(jnp.all((u > 0.0) & (u < 1.0)), 0.0, -jnp.inf)

        # Any: blackjax annotates init with an rng_key that nss does not take
        algo: Any = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=ll,
                                 num_inner_steps=p, num_delete=K)
        meta = dict(kernel="blackjax.nss", inner_steps=p, blackjax=blackjax.__version__)

        def logz_of(s):
            return s.integrator.logZ, s.integrator.logZ_live

        def stats(s_before, info):
            ui = info.update_info
            nev = (jnp.sum(ui.num_expansions) + 2 * ui.num_expansions.size
                   + jnp.sum(ui.num_shrink))
            return jnp.stack([jnp.asarray(p, jnp.float64),
                              jnp.asarray(ui.num_expansions.size, jnp.float64),
                              nev.astype(jnp.float64),
                              jnp.sum(ui.num_expansions).astype(jnp.float64),
                              jnp.sum(ui.num_shrink).astype(jnp.float64)])

        def dead_of(info):
            q = info.particles
            return q.position, q.loglikelihood, q.loglikelihood_birth

        def live_of(s):
            q = s.particles
            return q.position, q.loglikelihood, q.loglikelihood_birth

    def init(key):
        return algo.init(jax.random.uniform(key, (N, d)))

    max_iter = (600 * N - N) // K

    def chunk(state, key, it):
        def go_on(s, i):
            lz, lzl = logz_of(s)
            return (i < max_iter) & (jnp.logaddexp(lz, lzl) - lz > 0.1)

        def cond(c):
            return (c[3] < CHUNK) & go_on(c[0], c[2])

        def body(c):
            s, k, i, j, pos, ll_, lb, st = c
            k, sk = jax.random.split(k)
            s2, info = algo.step(sk, s)
            # keep the types of the loop carry (the kernel returns int64 sums under x64)
            s2 = jax.tree.map(lambda n, o: jnp.asarray(n).astype(jnp.asarray(o).dtype),
                              s2, s)
            x, lk, b = dead_of(info)
            z = jnp.zeros_like(j)
            return (s2, k, i + 1, j + 1,
                    jax.lax.dynamic_update_slice(pos, x, (j * K, z)),
                    jax.lax.dynamic_update_slice(ll_, lk, (j * K,)),
                    jax.lax.dynamic_update_slice(lb, b, (j * K,)),
                    st.at[j].set(stats(s, info)))

        c0 = (state, key, it, jnp.zeros((), jnp.int64), jnp.zeros((CHUNK * K, d)),
              jnp.zeros(CHUNK * K), jnp.zeros(CHUNK * K), jnp.zeros((CHUNK, 5)))
        s, k, i, j, pos, lk, b, st = jax.lax.while_loop(cond, body, c0)
        return s, k, i, j, pos, lk, b, st, ~go_on(s, i)

    return init, chunk, live_of, meta, max_iter


def _git(p):
    import subprocess

    try:
        return subprocess.check_output(["git", "-C", str(p), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def run(family, pname, d, config, seeds, kernel_dir=None, out_dir=None):
    os.environ["JAX_ENABLE_X64"] = "1"
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.scipy.special import logsumexp

    import problems as pb

    if family == "aw":
        kernel_dir = kernel_dir or os.environ.get("NSAW_KERNEL_DIR")
        if not kernel_dir:
            raise SystemExit(
                "NS-AW needs --kernel-dir (src/ of a blackjax_ns_gw clone)")
    out_dir = Path(out_dir or ROOT / "results/comparison" / family)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in seeds
            if not (out_dir / f"{pname}_d{d}_{config}_s{s}.npz").exists()]
    if not todo:
        print(f"{family} {pname} d{d} {config}: all seeds done", flush=True)
        return
    prob = pb.get(pname, d)
    N = max(500, 20 * d)
    K = N // 2
    init, chunk, live_of, kmeta, max_iter = build(family, config, prob, d, N, K,
                                                  kernel_dir)
    from blackjax.ns import base as ns_base
    from blackjax.ns.utils import log_weights

    # Any: NSInfo has other fields in the blackjax of NS-AW (extra "compare-aw")
    NSInfo: Any = ns_base.NSInfo

    if family == "aw":
        def mk_dead(x, lk, b):
            return NSInfo(x, lk, b, jnp.zeros_like(lk), None)
    else:
        from blackjax.ns.base import StateWithLogLikelihood

        def mk_dead(x, lk, b):
            return NSInfo(StateWithLogLikelihood(x, jnp.zeros_like(lk), lk, b), None)
    dev, cpu = jax.devices()[0], jax.devices("cpu")[0]
    t0 = time.time()  # ahead-of-time compilation (the same shapes for every seed)
    init_c = jax.jit(init).lower(jax.random.key(0)).compile()
    s_ex = init_c(jax.random.key(0))
    chunk_c = jax.jit(chunk).lower(s_ex, jax.random.key(0),
                                   jnp.zeros((), jnp.int64)).compile()
    compile_s = time.time() - t0
    print(f"# {family} {pname} d={d} {config} N={N} K={K} {kmeta} {dev} "
          f"compile {compile_s:.1f}s", flush=True)
    timed_out = False
    for seed in todo:
        f = out_dir / f"{pname}_d{d}_{config}_s{seed}.npz"
        base = dict(problem=pname, d=d, config=config, seed=seed, family=family,
                    N=N, K=K)
        if timed_out:  # a previous seed hit the cap: record the skip
            meta = dict(base, stop_reason="skipped_after_timeout")
            np.savez_compressed(f, u=np.zeros((0, d)), counts=np.zeros(0, int),
                                meta=json.dumps(meta))
            continue
        k_init, k_run = jax.random.split(jax.random.key(seed))
        t0 = time.time()
        s = init_c(k_init)
        it, key = jnp.zeros((), jnp.int64), k_run
        P, L, B, ST = [], [], [], []
        while True:
            s, key, it, j, pos, lk, b, st, done = chunk_c(s, key, it)
            j = int(j)
            P.append(np.asarray(pos[: j * K]))
            L.append(np.asarray(lk[: j * K]))
            B.append(np.asarray(b[: j * K]))
            ST.append(np.asarray(st[:j]))
            if bool(done):
                stop = "max_dead" if int(it) >= max_iter else "dlogz"
                break
            if time.time() - t0 > CAP:
                stop = "timeout"
                break
        jax.block_until_ready(s)
        wall = time.time() - t0
        niter = int(it)
        ST = np.concatenate(ST)
        if stop == "timeout":
            timed_out = True
            meta = dict(base, stop_reason="timeout", niter=niter, wall_s=wall, **kmeta)
            np.savez_compressed(f, u=np.zeros((0, d)), counts=np.zeros(0, int),
                                meta=json.dumps(meta))
            print(f"{family} {pname} d{d} {config} s{seed}: TIMEOUT after {wall:.0f}s",
                  flush=True)
            continue
        lx, ll_, lb = live_of(s)
        x = np.concatenate(P + [np.asarray(lx)])
        lls = np.concatenate(L + [np.asarray(ll_)])
        lbs = np.concatenate(B + [np.asarray(lb)])
        with jax.default_device(cpu):  # weight simulations on the CPU (GPU memory)
            dead = mk_dead(jnp.asarray(x), jnp.asarray(lls), jnp.asarray(lbs))
            lw = log_weights(jax.random.key(1000 + seed), dead, 200)
            lzs = logsumexp(lw, axis=0)
            lz, err = float(lzs.mean()), float(lzs.std())
            lwm = lw.mean(-1)
            w = jnp.exp(lwm - logsumexp(lwm))
            off = jax.random.uniform(jax.random.key(2000 + seed))
            pos_ = (jnp.arange(NPOST) + off) / NPOST
            idx = np.asarray(jnp.minimum(jnp.searchsorted(jnp.cumsum(w), pos_),
                                         w.size - 1))
            wn = np.asarray(w, np.float64)
        uniq, counts = np.unique(idx, return_counts=True)
        newpts = niter * K
        if family == "aw":
            _, nacc, ncall, nprop, nmax = ST.sum(0)
            fam = dict(neval=int(ncall), proposals=int(nprop), nacc=int(nacc),
                       acc_rate=float(nacc / max(nprop, 1)),
                       calls_per_point=float(ncall / newpts),
                       steps_per_point=float(nprop / newpts),
                       num_walks_mean=float(ST[:, 0].mean()), maxmcmc_hits=int(nmax))
        else:
            _, nsl, nev, _, _ = ST.sum(0)
            fam = dict(neval=int(nev), proposals=int(nev), slices=int(nsl),
                       calls_per_point=float(nev / newpts),
                       steps_per_point=float(nsl / newpts),
                       calls_per_slice=float(nev / max(nsl, 1)))
        meta = dict(base, prec="f64", logz=lz, logz_err=err, niter=niter,
                    max_iter=max_iter,
                    stop_reason=stop, wall_s=wall, compile_s=compile_s,
                    ess=float(1.0 / np.sum((wn / wn.sum()) ** 2)),
                    n_unique=int(len(counts)),
                    device=str(dev), jax=jax.__version__,
                    finished=time.strftime("%Y-%m-%dT%H:%M:%S"), **kmeta, **fam)
        tmp = f.with_name(f.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, u=x[uniq], counts=counts, meta=json.dumps(meta))
        os.replace(tmp, f)
        print(f"{family} {pname} d{d} {config} s{seed}: lnZ {lz:.3f} +- {err:.3f} "
              f"(exact {prob['logz']:.3f}) calls {meta['neval']:.3g} wall {wall:.2f}s "
              f"iterations {niter} {stop}", flush=True)


def main(argv):
    import argparse

    from run_nestde import seeds_of

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("family", choices=("aw", "nss"))
    ap.add_argument("problem")
    ap.add_argument("d", type=int)
    ap.add_argument("config", help="a<n_accept> for aw, p<inner steps> for nss")
    ap.add_argument("seeds")
    ap.add_argument("--kernel-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run(a.family, a.problem, a.d, a.config, seeds_of(a.seeds), a.kernel_dir, a.out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main(sys.argv[1:])
