#!/usr/bin/env python
"""Make the two README animations of NestDE.

    python assets/animations/make_animations.py [a1|a2|all]

A1 (nestde_iteration.gif): the steps of a NestDE iteration on a 2-D correlated
Gaussian with N = 40 live points and K = 20, drawn from a real run.
A2 (nestde_live_points.gif): live points and reconstructed posterior during the runs
of the four 2-D problems of Fig. 3 of the paper (default settings, seed 0).
GIFs go to assets/animations/, MP4s to results/animations/ (needs imageio-ffmpeg).
Double precision and default settings, as in the paper; needs the "notebooks" extra.
"""

import subprocess
import sys
import warnings
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)  # double precision, as in the paper

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from jax import random  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import problems as pb  # noqa: E402  (benchmark problems; also puts src/ on the path)

import nestde  # noqa: E402

MP4_DIR = ROOT / "results" / "animations"
# colors of Fig. 2 of the paper (DE move schematic)
C = dict(
    clone="#7A9CC6",
    donor="#E39B6B",
    donor_edge="#B5703F",
    removed="#8A8A8A",
    ink="#333333",
    prev="#9A9A9A",
    region="#C9D8EA",
    post="#0072B2",
    reject="#D62728",
)
DPI = 200  # sharp text and markers on GitHub


# ------------------------------------------------------------------ output
def render(fig):
    """Current figure as an (h, w, 3) uint8 array."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def save(frames, durations, name):
    """Write frames (with per-frame durations in ms) as a looping GIF and an MP4."""
    sample = np.concatenate(frames[:: max(1, len(frames) // 12)], axis=0)
    palette = Image.fromarray(sample).quantize(
        colors=96, method=Image.Quantize.MEDIANCUT
    )
    imgs = [
        Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE)
        for f in frames
    ]
    gif = HERE / f"{name}.gif"
    imgs[0].save(
        gif,
        save_all=True,
        append_images=imgs[1:],
        duration=list(durations),
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(
        f"wrote {gif.relative_to(ROOT)}: {gif.stat().st_size / 1e6:.2f} MB, "
        f"{len(frames)} frames, {sum(durations) / 1000:.1f} s"
    )
    try:
        import imageio_ffmpeg
    except ImportError:
        print("imageio-ffmpeg is not installed: no MP4")
        return
    MP4_DIR.mkdir(parents=True, exist_ok=True)
    mp4 = MP4_DIR / f"{name}.mp4"
    h, w = frames[0].shape[:2]
    fps = 25
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f, dur in zip(frames, durations):
        for _ in range(max(1, round(dur * fps / 1000))):
            proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {mp4.relative_to(ROOT)}: {mp4.stat().st_size / 1e6:.2f} MB")


# ------------------------------------------------------------------ A1
TH, A_AX = np.radians(25.0), 0.15  # orientation and major axis, as in Fig. 2
B_AX = 0.31 * A_AX  # minor axis
N1, K1, M1 = 40, 20, 50  # live points, batch size, steps per new point (default)
SHOWN = 3  # iterations shown


def a1_loglike(u):
    """Correlated (tilted) Gaussian in the unit square, as in Fig. 2 of the paper."""
    v = u - 0.5
    p = jnp.cos(TH) * v[0] + jnp.sin(TH) * v[1]
    q = -jnp.sin(TH) * v[0] + jnp.cos(TH) * v[1]
    return -0.5 * ((p / A_AX) ** 2 + (q / B_AX) ** 2)


def contour_xy(level):
    """Points of the contour ln L = level (an ellipse) in the unit square."""
    r = np.sqrt(max(-2.0 * float(level), 0.0))
    t = np.linspace(0, 2 * np.pi, 200)
    p, q = A_AX * r * np.cos(t), B_AX * r * np.sin(t)
    return (
        0.5 + np.cos(TH) * p - np.sin(TH) * q,
        0.5 + np.sin(TH) * p + np.cos(TH) * q,
    )


def a1_replay(res, seed):
    """Replay the run step by step with the sampler's own random draws (adaptive moves).

    a1_replay(res, seed) -> list of iterations, each a dict with the live points, the
    threshold, clones, donors and every DE step of the K new points.
    Same keys and operations as nestde.adaptive (no clustering, default options); the
    combination probabilities of each iteration are read from res.diag["p"].  The replay
    must reproduce the dead points and the final live points of res (checked, to
    rounding).
    """
    N, K, d, m = N1, K1, 2, M1
    H = (N - K) // 2
    vll = jax.vmap(a1_loglike)
    ad = nestde.adaptive.DEFAULT_ADAPT
    e_l, c_l = jnp.meshgrid(
        jnp.asarray(ad["mult_levels"]), jnp.asarray(ad["cr_levels"]), indexing="ij"
    )
    arm_e, arm_cr = e_l.ravel(), c_l.ravel()
    dims = jnp.arange(d)
    csz = max(c for c in range(1, min(m, 16) + 1) if m % c == 0)  # steps per block

    @jax.jit
    def block(x, lx, donor, lstar, ab, mask, g, eps):
        def step(carry, xs):
            x, ll = carry
            ab, mask, g, eps = xs
            dd = donor[ab]
            prop = x + mask * (g[:, None] * (dd[0] - dd[1]) + eps)
            inside = jnp.all((prop > 0.0) & (prop < 1.0), axis=1)
            lp = vll(jnp.clip(prop, 0.0, 1.0))
            ok = inside & (lp > lstar)
            new = (jnp.where(ok[:, None], prop, x), jnp.where(ok, lp, ll))
            return new, (x, prop, ok)

        return jax.lax.scan(step, (x, lx), (ab, mask, g, eps))

    k_init, key = random.split(random.key(seed))
    u = random.uniform(k_init, (N, d))
    logl = vll(u)
    its, dead = [], []
    for t in range(int(res.niter)):
        key, kp, ks, kw = random.split(key, 4)
        live = np.asarray(u)
        o = jnp.argsort(logl)
        u, logl = u[o], logl[o]
        lstar = logl[K - 1]
        dead.append(np.asarray(u[:K]))
        pick = nestde.sampler._split_survivors(kp, N - K, K, H)  # random split C / D
        pool, lpool = u[pick], logl[pick]
        clone, donor, lclone = pool[:, 0], pool[:, 1], lpool[:, 0]
        start = random.randint(ks, (K,), 0, H)
        x, lx = clone[start], lclone[start]
        logp = jnp.log(jnp.asarray(res.diag["p"][t]).reshape(1, -1))[
            jnp.zeros(K, jnp.int32)
        ]
        xs_, props, oks, abs_ = [], [], [], []
        for b in range(m // csz):
            k0, k1, k2, k3, k4, k5, k6 = random.split(random.fold_in(kw, b), 7)
            ab = random.randint(k0, (csz, 2, K), 0, jnp.array([[H], [H - 1]]))
            ab = ab.at[:, 1].set((ab[:, 0] + 1 + ab[:, 1]) % H)
            arm = random.categorical(k3, logp, axis=-1, shape=(csz, K))
            force = random.randint(k1, (csz, K), 0, d)
            mask = (random.uniform(k2, (csz, K, d)) < arm_cr[arm][..., None]) | (
                dims == force[..., None]
            )
            base = 2.38 / jnp.sqrt(2.0 * jnp.maximum(1.0, mask.sum(-1)))
            isj = random.uniform(k5, (csz, K)) < ad["jump_prob"]
            g = jnp.where(isj, 1.0, base * jnp.exp2(arm_e[arm]))
            eps = 1e-4 * random.normal(k6, (csz, K, d))
            (x, lx), (xb, pr, ok) = block(x, lx, donor, lstar, ab, mask, g, eps)
            xs_.append(np.asarray(xb))
            props.append(np.asarray(pr))
            oks.append(np.asarray(ok))
            abs_.append(np.asarray(ab))
        its.append(
            dict(
                live=live,
                dead=np.asarray(u[:K]),
                lstar=float(lstar),
                surv=np.asarray(u[K:]),
                clone=np.asarray(clone),
                donor=np.asarray(donor),
                x=np.concatenate(xs_),
                prop=np.concatenate(props),
                ok=np.concatenate(oks),
                ab=np.concatenate(abs_),
                new=np.asarray(x),
            )
        )
        u, logl = jnp.concatenate([x, u[K:]]), jnp.concatenate([lx, logl[K:]])
    n = int(res.niter) * K
    o = np.argsort(np.asarray(logl))
    # equal to rounding (jit and eager arithmetic may differ in the last bit)
    tol = dict(rtol=0.0, atol=1e-12)
    dead_run, live_run = np.asarray(res.u[:n]), np.asarray(res.u[n:])
    assert np.allclose(np.concatenate(dead), dead_run, **tol), "replay != run"
    assert np.allclose(np.asarray(u)[o], live_run, **tol), "replay != run"
    return its


def pick_walkers(it, nwalk, nstep, lo=0.012):
    """Walkers whose first moves are visible, preferring an accept and a reject."""
    best = []
    for w in range(K1):
        dx = np.linalg.norm(it["prop"][:nstep, w] - it["x"][:nstep, w], axis=1)
        if dx.min() < lo:
            continue
        ok = it["ok"][:nstep, w]
        best.append((-(int(ok.any()) + int((~ok).any())), -dx.min(), w))
    best.sort()
    return [w for *_, w in best[:nwalk]] or list(range(nwalk))


def make_a1():
    """A1: three iterations of NestDE, step by step, with ln X and ln Z on the side."""
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):  # replay of the run on the CPU
        res = nestde.make_sampler(a1_loglike, 2, nlive=N1, nbatch=K1)(random.key(0))
        its = a1_replay(res, 0)
        _, logw = nestde.adaptive._dlogx_and_logw(res.logl, res.n)
        dlogx, _ = nestde.adaptive._dlogx_and_logw(res.logl, res.n)
    logw, dlogx = np.asarray(logw), np.asarray(dlogx)
    niter = int(res.niter)
    lnx = np.concatenate(
        [[0.0], np.cumsum(dlogx[: niter * K1].reshape(niter, K1).sum(1))]
    )
    lnz = [
        np.logaddexp.reduce(logw[: i * K1]) if i else -np.inf for i in range(niter + 1)
    ]
    lnz_final = float(np.logaddexp.reduce(logw))
    g = (np.arange(4000) + 0.5) / 4000
    G1, G2 = np.meshgrid(g, g)
    ll = np.asarray(jax.vmap(jax.vmap(a1_loglike))(jnp.stack([G1, G2], -1)))
    lnz_exact = float(np.log(np.mean(np.exp(ll))))

    fig = plt.figure(figsize=(6.2, 4.0), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.03, 0.12, 0.58, 0.8])
    bx1 = fig.add_axes([0.71, 0.58, 0.27, 0.32])
    bx2 = fig.add_axes([0.71, 0.14, 0.27, 0.32])
    frames, durs = [], []

    def side(t_done):
        for b in (bx1, bx2):
            b.cla()
            b.tick_params(labelsize=7)
        i = np.arange(niter + 1)
        bx1.plot(i, lnx, "-", color="0.8", lw=1)
        bx1.plot(i, -np.log(2) * i, ":", color="0.5", lw=0.8)
        bx1.plot(i[: t_done + 1], lnx[: t_done + 1], "o-", color=C["post"], ms=3, lw=1)
        bx1.set_title(r"$\ln X$ (dotted: $-i\,\ln 2$)", fontsize=8)
        z = np.array(
            lnz[1:niter] + [lnz_final]
        )  # after the last iteration: with the live points
        bx2.plot(i[1:], z, "-", color="0.8", lw=1)
        bx2.axhline(lnz_exact, color="k", ls="--", lw=0.8)
        if t_done:
            bx2.plot(i[1 : t_done + 1], z[:t_done], "o-", color=C["post"], ms=3, lw=1)
        bx2.set_title(r"running $\ln Z$ (dashed: exact)", fontsize=8)
        bx2.set_xlabel("iteration", fontsize=8)
        bx2.set_ylim(min(z.min(), lnz_exact) - 0.5, max(z.max(), lnz_exact) + 0.5)

    def base(title, it, prev, cur=None, live=None, fill=True):
        ax.cla()
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
        if prev is not None:
            ax.plot(*contour_xy(prev), ls=(0, (4, 2)), color=C["prev"], lw=1)
        if cur is not None:
            cx, cy = contour_xy(cur)
            if fill:
                ax.fill(cx, cy, color=C["region"], alpha=0.45, lw=0)
            ax.plot(cx, cy, color=C["ink"], lw=1)
        if live is not None:
            ax.plot(live[:, 0], live[:, 1], "o", color=C["ink"], ms=3.2, ls="none")
        ax.set_title(title, fontsize=9, loc="left")

    def cd_markers(it, alpha=1.0):
        ax.plot(
            it["clone"][:, 0],
            it["clone"][:, 1],
            "o",
            mfc="white",
            mec=C["clone"],
            ms=6,
            mew=1.2,
            ls="none",
            alpha=alpha,
        )
        ax.plot(
            it["donor"][:, 0],
            it["donor"][:, 1],
            "s",
            mfc=C["donor"],
            mec=C["donor_edge"],
            ms=5.5,
            mew=0.8,
            ls="none",
            alpha=alpha,
        )

    def removed(it):
        ax.plot(
            it["dead"][:, 0],
            it["dead"][:, 1],
            "x",
            color=C["removed"],
            ms=5,
            mew=1.2,
            ls="none",
        )

    def arrow(p0, p1, color, lw=1.2):
        ax.add_patch(
            FancyArrowPatch(
                p0,
                p1,
                arrowstyle="-|>",
                mutation_scale=9,
                color=color,
                lw=lw,
                shrinkA=0,
                shrinkB=0,
                zorder=6,
            )
        )

    def legend():
        h = [
            Line2D(
                [], [], color=C["ink"], marker="o", ls="none", ms=4, label="live point"
            ),
            Line2D(
                [],
                [],
                color=C["removed"],
                marker="x",
                ls="none",
                ms=5,
                mew=1.2,
                label="removed",
            ),
            Line2D(
                [],
                [],
                mfc="white",
                mec=C["clone"],
                marker="o",
                ls="none",
                ms=6,
                mew=1.2,
                label="clone",
            ),
            Line2D(
                [],
                [],
                mfc=C["donor"],
                mec=C["donor_edge"],
                marker="s",
                ls="none",
                ms=5,
                label="donor",
            ),
            Patch(facecolor=C["region"], edgecolor=C["ink"], label=r"$L > L^*$"),
            Line2D([], [], color=C["prev"], ls=(0, (4, 2)), label="previous $L^*$"),
        ]
        fig.legend(
            handles=h,
            loc="lower left",
            bbox_to_anchor=(0.0, 0.0),
            ncol=3,
            fontsize=7.2,
            frameon=False,
            handletextpad=0.3,
            columnspacing=0.8,
        )

    def add(n, ms=90):
        frame = render(fig)
        for _ in range(n):
            frames.append(frame)
            durs.append(ms)

    legend()
    prev = None
    for t in range(SHOWN):
        it = its[t]
        side(t)
        hdr = f"Iteration {t + 1}: "
        base(hdr + f"N = {N1} live points", it, None, prev, it["live"])
        add(5)
        base(
            hdr + f"remove the K = {K1} lowest; new threshold $L^*$",
            it,
            prev,
            it["lstar"],
            it["surv"],
        )
        removed(it)
        side(t + 1)
        add(8)
        base(
            hdr + "survivors: split at random into clones C and donors D",
            it,
            prev,
            it["lstar"],
        )
        removed(it)
        cd_markers(it)
        add(6)
        nwalk, nstep = (2, 2) if t == 0 else (1, 2)
        for w in pick_walkers(it, nwalk, nstep):
            x0 = it["x"][0, w]
            base(hdr + "a new point starts as a copy of a clone", it, prev, it["lstar"])
            cd_markers(it, 0.6)
            ax.plot(*x0, "o", color=C["clone"], ms=8, mec=C["ink"], mew=1.0, zorder=7)
            add(2)
            for s in range(nstep):
                x, pr, ok = it["x"][s, w], it["prop"][s, w], it["ok"][s, w]
                ua, ub = it["donor"][it["ab"][s, 0, w]], it["donor"][it["ab"][s, 1, w]]
                txt = hdr + f"DE step {s + 1} of {M1}: "
                base(txt + r"donor difference $u_a - u_b$", it, prev, it["lstar"])
                cd_markers(it, 0.6)
                ax.plot(
                    *x, "o", color=C["clone"], ms=8, mec=C["ink"], mew=1.0, zorder=7
                )
                for q in (ua, ub):
                    ax.plot(
                        *q,
                        "s",
                        mfc=C["donor"],
                        mec=C["donor_edge"],
                        ms=8,
                        mew=1.2,
                        zorder=7,
                    )
                arrow(ub, ua, C["donor_edge"])
                add(3)
                moved = np.flatnonzero(pr != x)  # coordinates selected by the crossover
                along = (
                    ""
                    if len(moved) == 2
                    else f" along $u_{moved[0] + 1}$ only (crossover)"
                )
                ax.set_title(
                    txt + r"move $\gamma\,(u_a - u_b)$" + along, fontsize=9, loc="left"
                )
                arrow(x, pr, C["ink"], 1.4)
                add(3)
                if ok:
                    ax.set_title(
                        txt + r"accepted: inside $L^*$", fontsize=9, loc="left"
                    )
                    ax.plot(*pr, "*", color=C["ink"], ms=11, zorder=8)
                    add(3)
                else:
                    where = (
                        "outside $L^*$"
                        if np.all((pr > 0) & (pr < 1))
                        else "outside the box"
                    )
                    ax.set_title(txt + "rejected: " + where, fontsize=9, loc="left")
                    ax.plot(*pr, "X", color=C["reject"], ms=11, zorder=8)
                    add(2)
                    ax.lines[-1].remove()
                    add(1)
        for s in list(range(0, M1, 5)) + [M1]:
            base(
                hdr + f"all K = {K1} new points move together (step {s} of {M1})",
                it,
                prev,
                it["lstar"],
                it["surv"],
            )
            pos = it["new"] if s == M1 else it["x"][s]
            ax.plot(
                pos[:, 0],
                pos[:, 1],
                "o",
                color=C["clone"],
                mec=C["ink"],
                mew=0.5,
                ms=5,
                ls="none",
                zorder=7,
            )
            add(1, 100)
        prev = it["lstar"]
    side(SHOWN)
    nxt = its[SHOWN]["live"] if SHOWN < len(its) else None
    base(
        f"Iteration {SHOWN + 1}: N = {N1} live points; and so on, until ln Z converges",
        None,
        None,
        prev,
        nxt,
    )
    add(10)
    plt.close(fig)
    save(frames, durs, "nestde_iteration")


# ------------------------------------------------------------------ A2
MASS, G2, NPOST = (0.865, 0.393), 120, 60_000
PANELS = [
    ("rosen", "Rosenbrock", (0.25, 0.85), (0.40, 1.00)),
    ("shell", "Gaussian shell", (0.22, 0.78), (0.22, 0.78)),
    ("egg", "egg-box", (0.0, 1.0), (0.0, 1.0)),
    ("mix4", "4-mode mixture", (0.15, 0.85), (0.15, 0.85)),
]
SMOOTH = {"shell": 6.0}  # smoothing in bins (3.2 otherwise), as in Fig. 3


def levels(h):
    """Density levels enclosing 86.5% and 39.3% of a histogram."""
    v = np.sort(h.ravel())[::-1]
    if v.sum() <= 0:  # no point inside the panel yet
        return [np.inf, np.inf]
    c = np.cumsum(v) / v.sum()
    return [v[np.searchsorted(c, m)] for m in MASS]


def hist(x, w, xr, yr, sm):
    """Weighted G x G histogram of a panel, smoothed as in Fig. 3, and bin centers."""
    h, ex, ey = np.histogram2d(x[:, 0], x[:, 1], bins=G2, range=[xr, yr], weights=w)
    return gaussian_filter(h, sm), 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])


def a2_runs(name):
    """Live points after each iteration, and the weighted dead points, of one run.

    The live points after i iterations are those of the same run stopped after i
    iterations (max_iter=i): the random keys are split per iteration, so it takes the
    same steps as the full run, which is checked against the full run's dead points.
    """
    prob = pb.get(name, 2)
    run = nestde.make_sampler(prob["loglike"], 2)  # default settings
    full = run(random.key(0))
    N, K = nestde.default_settings(2)["nlive"], nestde.default_settings(2)["nbatch"]
    niter = int(full.niter)
    k_init, _ = random.split(random.key(0))
    live = [np.asarray(random.uniform(k_init, (N, 2)))]  # before the first iteration
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", nestde.MaxDeadWarning)
        for i in range(1, niter):
            r = nestde.make_sampler(prob["loglike"], 2, max_iter=i)(random.key(0))
            assert np.array_equal(np.asarray(r.u[: i * K]), np.asarray(full.u[: i * K]))
            live.append(np.asarray(r.u[i * K :]))
    live.append(np.asarray(full.u[niter * K :]))
    _, logw = nestde.adaptive._dlogx_and_logw(full.logl, full.n)
    return prob, full, np.asarray(logw), live, K


def make_a2():
    """A2: live points and posterior, one frame per iteration, in 2 x 2 panels."""
    data = {name: a2_runs(name) for name, *_ in PANELS}
    nmax = max(len(v[3]) - 1 for v in data.values())
    exact = {}
    for name, _, xr, yr in PANELS:
        prob = data[name][0]
        xe = prob["sample"](400_000, np.random.default_rng(7))
        he, cx, cy = hist(xe, None, xr, yr, SMOOTH.get(name, 3.2))
        exact[name] = (he, cx, cy)
    fig, axs = plt.subplots(2, 2, figsize=(6.0, 6.6), dpi=DPI, facecolor="white")
    fig.subplots_adjust(
        left=0.03, right=0.97, top=0.875, bottom=0.12, wspace=0.08, hspace=0.22
    )
    frames, durs = [], []
    for i in range(nmax + 1):
        for ax, (name, title, xr, yr) in zip(axs.ravel(), PANELS):
            prob, full, logw, live, K = data[name]
            niter = len(live) - 1
            j = min(i, niter)
            ax.cla()
            ax.set(xlim=xr, ylim=yr, aspect="equal", xticks=[], yticks=[])
            m = (
                len(logw) if j == niter else j * K
            )  # dead points so far (all at the end)
            if m:
                w = np.exp(logw[:m] - logw[:m].max())
                h, cx, cy = hist(
                    np.asarray(full.u[:m]), w, xr, yr, SMOOTH.get(name, 3.2)
                )
                lv, top = levels(h), h.max() * 1.01
                if lv[0] < lv[1] < top:  # early on, the levels can coincide: skip them
                    ax.contourf(
                        cx, cy, h.T, levels=lv + [top], colors=[C["post"]], alpha=0.35
                    )
                if lv[1] < top:
                    ax.contourf(
                        cx, cy, h.T, levels=[lv[1], top], colors=[C["post"]], alpha=0.65
                    )
            he, cx, cy = exact[name]
            ax.contour(cx, cy, he.T, levels=levels(he), colors="k", linewidths=0.8)
            ax.plot(
                live[j][:, 0], live[j][:, 1], ".", color=C["ink"], ms=1.6, ls="none"
            )
            lz = np.logaddexp.reduce(logw[:m]) if m else -np.inf
            state = "end of run" if j == niter else f"iteration {j}"
            ax.set_title(f"{title}: {state}", fontsize=9)
            lzs = "−∞" if not np.isfinite(lz) else f"{lz:.2f}"
            ax.text(
                0.02,
                0.02,
                f"ln Z = {lzs}  (exact {round(prob['logz'], 2) + 0.0:.2f})",
                transform=ax.transAxes,
                fontsize=7.5,
                va="bottom",
                bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1.5),
            )
        fig.texts.clear()
        h = [
            Line2D(
                [], [], color=C["ink"], marker=".", ls="none", ms=6, label="live points"
            ),
            Patch(
                facecolor=C["post"],
                alpha=0.5,
                label="posterior from the weighted dead points",
            ),
            Line2D([], [], color="k", lw=0.8, label="exact posterior"),
        ]
        if fig.legends:
            fig.legends[0].remove()
        fig.legend(
            handles=h,
            loc="lower center",
            ncol=3,
            fontsize=7,
            frameon=False,
            bbox_to_anchor=(0.5, 0.055),
        )
        last = i == nmax
        note = (
            "End: the live points are more concentrated than the posterior,"
            "\nwhich is given by the weighted dead points."
            if last
            else "Live points and posterior after each iteration (default settings)"
        )
        fig.text(0.5, 0.99, note, ha="center", va="top", fontsize=8.5)
        fig.text(
            0.5,
            0.012,
            "contours enclose 39.3% and 86.5% of the probability",
            ha="center",
            fontsize=7,
            color="0.35",
        )
        frame = render(fig)
        frames.append(frame)
        durs.append(1000 if i == 0 else 900)
    durs[-1] = 3000  # hold the last frame
    plt.close(fig)
    save(frames, durs, "nestde_live_points")
    return data


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("a1", "all"):
        make_a1()
    if what in ("a2", "all"):
        make_a2()
