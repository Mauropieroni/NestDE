"""Compare our DE nested sampler with emcee (posterior only, no evidence).

  python bench_vs_emcee.py [--problems gauss5,mix2_d2] [--seeds 3] [--moves stretch,de]
                           [--emcee-max-steps 20000] [--device cpu|gpu] [--out
                           results/vs_emcee_cpu.json]

emcee setup: walkers initialised from the unit-cube prior (same information NS gets),
`vectorize=True` (each half-ensemble block is one jitted, vmapped JAX call, float64),
run in chunks until steps >= 50 * max_dim tau (integrated autocorrelation time,
emcee.autocorr, tol=0) or --emcee-max-steps.  Burn-in = 2*tau, thin = tau/2.
  stretch : emcee.moves.StretchMove (default emcee move)
  de      : 0.8 DEMove + 0.2 DESnookerMove (closest relative of our kernel)
Reported per problem: wall time of run_mcmc only (jit warmed up; the numpy<->jax
callback per half-block is an overhead we do not have), t_match = time to reach
burn-in + our ESS effective samples at the measured tau (capped at t_sample),
likelihood evaluations (nwalkers * (steps+1)), N_eff = nwalkers*(steps-burn)/tau,
and accuracy vs truth: mean_e = max |mean err| / true std, std_e = max relative std
error, modew_e = max mode / cell weight error (emcee typically fails on multimodal
cases; a converged-looking tau there only means every walker stays in its mode).
Ours is run on the same problems for reference (same nlive/batch rules as
bench_vs_blackjax.py).
"""

import sys
import time

import bench_common as bc


def add_args(p):
    p.add_argument("--emcee-max-steps", type=int, default=20000)
    p.add_argument("--moves", default="stretch,de")
    p.add_argument("--chunk", type=int, default=250)
    p.add_argument("--nwalkers", type=int, default=None, help="default max(4*ndim, 64)")


def make_emcee_runner(case, moves, nwalkers, max_steps, chunk):
    import emcee
    import jax
    import jax.numpy as jnp
    import numpy as np  # emcee is numpy based (log-prob output, Generator seeds)

    d = case.ndim
    pt = case.prior_transform
    loglike_u = case.loglike if pt is None else (lambda u: case.loglike(pt(u)))

    @jax.jit
    def lp_jax(u):
        inside = jnp.all((u > 0.0) & (u < 1.0), axis=1)
        return jnp.where(inside, jax.vmap(loglike_u)(jnp.clip(u, 0.0, 1.0)), -jnp.inf)

    def lp(u):
        return np.asarray(lp_jax(u))

    lp(
        np.random.default_rng(0).uniform(size=(nwalkers // 2, d))
    )  # warm up jit (half-block shape)
    mv = (
        [(emcee.moves.StretchMove(), 1.0)]
        if moves == "stretch"
        else [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    )

    def run(seed):
        rng = np.random.default_rng(seed)
        sampler = emcee.EnsembleSampler(nwalkers, d, lp, moves=mv, vectorize=True)
        state = rng.uniform(size=(nwalkers, d))
        t_run, steps, tau = 0.0, 0, jnp.inf
        while steps < max_steps:
            t0 = time.perf_counter()
            state = sampler.run_mcmc(state, chunk, progress=False)
            t_run += time.perf_counter() - t0
            steps += chunk
            tau = float(jnp.max(sampler.get_autocorr_time(tol=0, quiet=True)))
            if jnp.isfinite(tau) and steps >= 50 * tau:
                break
        converged = bool(jnp.isfinite(tau) and steps >= 50 * tau)
        burn = int(2 * tau) if jnp.isfinite(tau) else steps // 2
        burn = min(burn, steps // 2)
        thin = max(1, int(tau / 2)) if jnp.isfinite(tau) else 1
        x = sampler.get_chain(discard=burn, thin=thin, flat=True)
        x_phys = jax.vmap(pt)(x) if pt is not None else x
        n_eff = nwalkers * (steps - burn) / tau
        return dict(
            steps=steps,
            tau=tau,
            converged=converged,
            time=t_run,
            burn=burn,
            neval=nwalkers * (steps + 1),
            n_eff=n_eff,
            x=x_phys,
            acc=float(jnp.mean(sampler.acceptance_fraction)),
        )

    return run


def main(argv):
    args = bc.parse(argv, __doc__, add_args)
    bc.setup(args)
    import jax.numpy as jnp

    out = dict(meta=bc.meta(args, ("emcee",)), problems={})
    print(out["meta"]["devices"], out["meta"]["versions"])
    hdr = (
        f"{'case':<13}{'method':<9}{'d':>4}{'nw':>5}{'steps':>7}{'tau':>7}{'conv':>5}"
        f"{'t_run[s]':>9}"
        f"{'t_match':>8}{'neval':>11}{'N_eff':>8}{'mean_e':>7}{'std_e':>7}"
        f"{'modew_e':>8}{'fail':>5}"
    )
    print(hdr)
    for name, case in bc.select_cases(args).items():
        cfg = bc.config_for(case, args)
        ours = bc.run_problem(
            bc.OursRunner(case, max_iter=args.max_iter, **cfg), case, args.seeds
        )
        target = ours["ess"]
        out["problems"][name] = {"ours": ours}
        print(
            f"{name:<13}{'ours':<9}{case.ndim:>4}{'':>5}{'':>7}{'':>7}{'':>5}"
            f"{ours['time']:>9.2f}"
            f"{ours['time']:>8.2f}{ours['neval']:>11.0f}{ours['ess']:>8.0f}"
            f"{ours['mean_err']:>7.2f}"
            f"{ours['std_err']:>7.2f}{ours['mode_err']:>8.3f}{ours['stat_fail']:>5d}",
            flush=True,
        )
        nw = args.nwalkers or max(4 * case.ndim, 64)
        nw += nw % 2
        for mv in args.moves.split(","):
            run = make_emcee_runner(case, mv, nw, args.emcee_max_steps, args.chunk)
            rows = []
            for s in range(args.seeds):
                r = run(s)
                x = r.pop("x")
                worst, nfail = bc.stat_devs(case, x, r["n_eff"])
                me, se, mo = bc.moment_errors(case, x)
                per_step = r["time"] / r["steps"]
                need = r["burn"] + target * r["tau"] / nw
                rows.append(
                    dict(
                        r,
                        t_match=min(r["time"], per_step * need),
                        mean_err=me,
                        std_err=se,
                        mode_err=mo,
                        stat_fail=nfail,
                    )
                )
            m = {
                k: float(jnp.mean(jnp.array([r[k] for r in rows])))
                for k in (
                    "steps",
                    "tau",
                    "time",
                    "t_match",
                    "neval",
                    "n_eff",
                    "mean_err",
                    "std_err",
                    "mode_err",
                    "acc",
                )
            }
            m.update(
                nwalkers=nw,
                converged=sum(r["converged"] for r in rows),
                seeds=args.seeds,
                stat_fail=sum(r["stat_fail"] for r in rows),
                runs=rows,
                target_ess=target,
            )
            out["problems"][name][f"emcee_{mv}"] = m
            print(
                f"{name:<13}{mv:<9}{case.ndim:>4}{nw:>5}{m['steps']:>7.0f}"
                f"{m['tau']:>7.1f}"
                f"{m['converged']:>3d}/{args.seeds:<1d}{m['time']:>9.2f}"
                f"{m['t_match']:>8.2f}{m['neval']:>11.0f}"
                f"{m['n_eff']:>8.0f}{m['mean_err']:>7.2f}{m['std_err']:>7.2f}"
                f"{m['mode_err']:>8.3f}"
                f"{m['stat_fail']:>5d}",
                flush=True,
            )
    bc.dump(args.out, out)


if __name__ == "__main__":
    main(sys.argv[1:])
