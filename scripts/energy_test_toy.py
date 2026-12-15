import argparse
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import chi2, norm
from tqdm import tqdm


def kernel(P, sigma_t, sigma_x):
    """Pooled kernel matrix of the events P = [u, x1, x2]."""
    Q = np.asarray(P, float)[:, :3] / np.array([sigma_t, sigma_x, sigma_x])
    return np.exp(-0.5 * cdist(Q, Q, "sqeuclidean"))


def T_from_labels(K, Z):
    # Optimisation trick by computing kernel sums for all permutations at once
    n, N = K.shape[0], int(Z[:, 0].sum())
    M = n - N
    kv = K.sum(axis=1)
    # sum over A x A (diagonal included)
    q = np.einsum("ij,ij->j", Z, K @ Z)
    # sum over A x all
    s = kv @ Z     
    # sum over Bbar x Bbar                          
    qb = kv.sum() - 2 * s + q 
    # sum over A x Bbar                 
    cross = s - q                            
    return (q - N) / (2 * N * (N - 1)) + (qb - M) / (2 * M * (M - 1)) - cross / (N * M)


def run_one_dataset(seed, ev_B, ev_Bbar, sigma_t, sigma_x, n_null):
    #As in EMD_Real.py: pooled matrix once, T_obs from the true labelling, T_null from permutations of the pool.
    rng = np.random.default_rng(seed)
    n_w = len(ev_B)
    n_pool = n_w + len(ev_Bbar)
    K = kernel(np.vstack([ev_B, ev_Bbar]), sigma_t, sigma_x)

    Z = np.zeros((n_pool, 1 + n_null))
    Z[:n_w, 0] = 1.0                                          
    for k in range(n_null):
        perm = rng.permutation(n_pool)
        Z[perm[:n_w], k + 1] = 1.0
    T = T_from_labels(K, Z)
    return T[0], T[1:]


def run_one_phase(sampler, weak_phase, seed, n_events, n_pseudo, n_null, sigma_t, sigma_x):
    seeds = np.random.SeedSequence(seed).spawn(n_pseudo)
    T_obs, T_null = np.empty(n_pseudo), np.empty((n_pseudo, n_null))
    for j, s in enumerate(seeds):
        rng = np.random.default_rng(s)
        B = sampler(n_events, weak_phase, +1, rng)[:, :3]
        Bbar = sampler(n_events, weak_phase, -1, rng)[:, :3]
        T_obs[j], T_null[j] = run_one_dataset(int(s.generate_state(1)[0]), B, Bbar, sigma_t, sigma_x, n_null)
    return T_obs, T_null


def pooled_p(null, obs):
    
    null = np.asarray(null, float).ravel()
    if not np.isfinite(null).all() or np.ptp(null) == 0:
        raise SystemExit("the null has no spread or contains NaN: check sigma_t / sigma_x and the sampler")
    shift = 0.0 if null.min() > 0 else null.min() - 0.05 * np.ptp(null)
    df, _, scale = chi2.fit(null - shift, floc=0.0)
    return chi2.sf(np.asarray(obs, float) - shift, df, loc=0.0, scale=scale), (df, shift, scale)


def _load_2d(path):
    a = np.load(path, allow_pickle=True)
    return np.stack([np.asarray(r, float) for r in a]) if a.dtype == object else a.astype(float)


def emd_p(null_file, obs_file):
    return pooled_p(_load_2d(null_file), _load_2d(obs_file))[0]


# ----------------------------------------------------------------------------- choice of sigma_t and sigma_x
def _T_grid(sampler, weak_phase, seed, n_events, grid_t, grid_x):
    rng = np.random.default_rng(seed)
    ev = np.vstack([sampler(n_events, weak_phase, +1, rng)[:, :3], sampler(n_events, weak_phase, -1, rng)[:, :3]])
    z = np.zeros((len(ev), 1))
    z[:n_events] = 1.0
    du2 = (ev[:, 0][:, None] - ev[:, 0][None, :]) ** 2
    dx2 = cdist(ev[:, 1:3], ev[:, 1:3], "sqeuclidean")
    K = np.empty_like(du2)
    out = np.empty((len(grid_t), len(grid_x)))
    for j, sx in enumerate(grid_x):
        for i, st in enumerate(grid_t):
            np.exp(-0.5 * (du2 / st**2 + dx2 / sx**2), out=K)
            out[i, j] = T_from_labels(K, z)[0]
    return out


def tune_sigmas(sampler, n_events, grid_t, grid_x, tune_phases, n_tune, seed, path="sigma_scan.png"):
    """
    Pick (sigma_t, sigma_x) by separation.  H0: n_tune datasets at weak phase 0 (B and Bbar identically distributed);
    H1: n_tune datasets at each tuning phase.  For every pair   d = (mean T_H1 - mean T_H0) / std T_H0   (null standard
    deviations by which T moves; proportional to the significance); the best pair maximises the mean of d over the
    phases.  Own seeds: the final scan runs on fresh events.  Returns best_t, best_x.
    """
    grid_t, grid_x = np.asarray(grid_t, float), np.asarray(grid_x, float)
    jobs = [0.0] + list(tune_phases)
    seeds = np.random.SeedSequence(seed).spawn(len(jobs) * n_tune)
    tasks = [(w, int(seeds[i * n_tune + j].generate_state(1)[0])) for i, w in enumerate(jobs) for j in range(n_tune)]
    res = Parallel(n_jobs=-1, backend="loky")(
        delayed(_T_grid)(sampler, w, sd, n_events, grid_t, grid_x) for w, sd in tqdm(tasks, desc="sigma_t, sigma_x scan"))
    T = np.array(res).reshape(len(jobs), n_tune, len(grid_t), len(grid_x))
    d = (T[1:].mean(axis=1) - T[0].mean(axis=0)) / T[0].std(axis=0, ddof=1)      # (n_phase, n_t, n_x)
    score = d.mean(axis=0)
    it, ix = np.unravel_index(np.argmax(score), score.shape)

    print("mean d over the tuning phases (rows: sigma_t, columns: sigma_x)")
    print("sigma_t \\ sigma_x " + "".join(f"{x:9.3g}" for x in grid_x))
    for i, st in enumerate(grid_t):
        print(f"{st:15.3g} " + "".join(f"{score[i, j]:9.2f}" for j in range(len(grid_x))))
    print(f"best: sigma_t = {grid_t[it]:g}, sigma_x = {grid_x[ix]:g}  (mean d = {score.max():.2f})")
    if (len(grid_t) > 1 and it in (0, len(grid_t) - 1)) or (len(grid_x) > 1 and ix in (0, len(grid_x) - 1)):
        print("  warning: the best point is on the edge of the grid; extend --tune-grid / --tune-grid-x")
    """
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.imshow(score, origin="lower", aspect="auto", cmap="viridis")
    for i in range(len(grid_t)):
        for j in range(len(grid_x)):
            ax.text(j, i, f"{score[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="w" if score[i, j] < 0.6 * score.max() else "k")
    ax.add_patch(plt.Rectangle((ix - 0.5, it - 0.5), 1, 1, fill=False, ec="#ff7f0e", lw=2.5))
    ax.set_xticks(range(len(grid_x)))
    ax.set_xticklabels([f"{x:g}" for x in grid_x], rotation=45)
    ax.set_yticks(range(len(grid_t)))
    ax.set_yticklabels([f"{t:g}" for t in grid_t])
    ax.set_xlabel(r"$\sigma_x$ (in $x = s/M^2$)")
    ax.set_ylabel(r"$\sigma_t$ (in $u = 1-e^{-st}$)")
    fig.colorbar(im, ax=ax).set_label(r"$(\langle T\rangle_{H_1}-\langle T\rangle_{H_0})/\sigma_{H_0}$")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    """
    return float(grid_t[it]), float(grid_x[ix])


# ----------------------------------------------------------------------------- plot
EMD_COLOURS = ["#1f77b4", "#d62728", "#9467bd", "#8c564b", "#17becf"]
NP_COLOUR = "#2ca02c"


def plot_p(phases, p, n_null, path, emd=None, sigma_t=None, sigma_x=None, nps=None, ymin=None):
    """Energy test, EMD and NP curves: median p with the 16-84 percent band of the datasets, 1-5 sigma lines."""
    # (label, values, colour, line style, marker)
    curves = [("Energy test" + (rf" ($\sigma_t={sigma_t:g},\ \sigma_x={sigma_x:g}$)" if sigma_t else ""), p, "#ff7f0e", "-", "o")]
    curves += [("EMD", pe, c, "--", "s") for (name, pe), c in zip((emd or {}).items(), EMD_COLOURS)]
    curves += [("NP", pn, NP_COLOUR, "-.", "^") for pn in (nps or {}).values()]

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    lowest = 1.0
    for label, values, colour, ls, marker in curves:
        lo, mid, hi = np.percentile(values, [16, 50, 84], axis=1)
        ax.fill_between(phases, lo, hi, color=colour, alpha=0.25, lw=0)
        ax.plot(phases, mid, color=colour, lw=2.0, marker=marker, ms=4, ls=ls, label=label)
        lowest = min(lowest, lo.min())
    for n in range(1, 6):
        pn = 2 * norm.sf(n)
        ax.axhline(pn, color="grey", ls=":", lw=1)
        ax.text(2 * np.pi * 1.01, pn, rf"${n}\sigma$", va="center", fontsize=9, color="grey")
    #ax.axhline(1.0 / (n_null + 1), color="k", ls="--", lw=0.8,
    #           label=r"$1/(N_{\rm null}+1)$: below, $p$ is a fit extrapolation")
    ax.set_yscale("log")
    ax.set_xlim(0, 2 * np.pi)
    # lower edge of the p axis: default two decades below the 5 sigma line, so the 1-5 sigma lines fill most of the
    # axis; curves and bands that go lower (extrapolated tails) run off the bottom edge
    ax.set_ylim(ymin if ymin else 2 * norm.sf(5) / 100, 2)
    print(ymin)
    ax.set_xticks(np.arange(0, 2 * np.pi + 0.1, np.pi / 2))
    ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_xlabel(r"weak phase $\gamma$")
    ax.set_ylabel(r"$p$-value")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _overlay(items, phases, what):
    """{name: p (n_weak, n_pseudo)} from NAME=null.npy,obs.npy items; missing files are skipped."""
    out = {}
    for item in items:
        name, files = item.split("=")
        try:
            out[name] = emd_p(*files.split(","))
        except OSError as e:
            print(f"skipping {what} {name}: {e}")
            continue
        if out[name].shape[0] != len(phases):
            raise SystemExit(f"{what} {name} has {out[name].shape[0]} phases but the energy scan has {len(phases)}; "
                             f"use --n-weak {out[name].shape[0]}")
    return out


def replot(a, phases, p, n_null, sigma_t=None, sigma_x=None):
    emd, nps = _overlay(a.emd, phases, "EMD"), _overlay(a.np, phases, "NP")
    name = "_".join(list(emd) + list(nps)) or "phase"
    plot_p(phases, p, n_null, f"energy_p_vs_{name}.png", emd, sigma_t, sigma_x, nps, a.ymin)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampler", default="dalitz_continuous:sample_events_continuous", help="module:function")
    ap.add_argument("--n-events", type=int, default=1000)
    ap.add_argument("--n-weak", type=int, default=20)
    ap.add_argument("--n-pseudo", type=int, default=100, help="datasets per phase")
    ap.add_argument("--n-null", type=int, default=200, help="permutations per dataset (all are pooled in the fit)")
    ap.add_argument("--sigma-t", type=float, default=None, help="time scale in u; default: chosen by the scan")
    ap.add_argument("--sigma-x", type=float, default=None,
                    help="Dalitz scale in x = s/M^2 (0.0072 = 0.2 GeV^2 / M_B^2); default: chosen by the scan")
    ap.add_argument("--tune-grid", type=float, nargs="*", default=[0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])
    ap.add_argument("--tune-grid-x", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--tune-phases", type=float, nargs="*", default=[25, 50, 75, 125, 150, 175],
                    help="weak phases (units of pi/100) used to choose the sigmas")
    ap.add_argument("--tune-n", type=int, default=40, help="datasets per phase in the sigma scan")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="energy_scan")
    ap.add_argument("--emd", nargs="*", default=["g1=T_null_all_g1_cont.npy,T_obs_all_g1_cont.npy",
                                                 "g2=T_null_all_g2_cont.npy,T_obs_all_g2_cont.npy",
                                                 "g3=T_null_all_g3_cont.npy,T_obs_all_g3_cont.npy"],
                    help="EMD curves to overlay, NAME=null.npy,obs.npy (e.g. mix=T_null_all_mix.npy,T_obs_all_mix.npy)")
    ap.add_argument("--np", nargs="*", default=["g3=NP_null_g3.npy,NP_cpv_g3.npy"],
                    help="Neyman-Pearson curves to overlay, NAME=null.npy,obs.npy (files saved by the NP script)")
    ap.add_argument("--ymin", type=float, default=None,
                    help="lower edge of the p-value axis (default: 1/100 of the 5 sigma p-value, ~5.7e-9)")
    ap.add_argument("--plot-only", action="store_true", help="skip the scan, re-plot from <out>.npz")
    a = ap.parse_args()

    if a.plot_only:
        d = np.load(f"{a.out}.npz")
        replot(a, d["phases"], d["p"], d["T_null"].size, float(d["sigma_t"]), float(d["sigma_x"]))
        return

    module, func = a.sampler.split(":")
    sampler = getattr(importlib.import_module(module), func)
    # 1. choose sigma_t, sigma_x on datasets
    if a.sigma_t is None or a.sigma_x is None:               
        grid_t = [a.sigma_t] if a.sigma_t is not None else a.tune_grid
        grid_x = [a.sigma_x] if a.sigma_x is not None else a.tune_grid_x
        a.sigma_t, a.sigma_x = tune_sigmas(sampler, a.n_events, grid_t, grid_x, a.tune_phases, a.tune_n, a.seed + 1000)
    print(f"using sigma_t = {a.sigma_t:g}, sigma_x = {a.sigma_x:g}")
    # 2. phase scan, units of pi/100
    weak = np.linspace(0, 200, a.n_weak)                       
    phases = weak * np.pi / 100
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(a.seed).spawn(a.n_weak)]
    res = Parallel(n_jobs=-1, backend="loky")(
        delayed(run_one_phase)(sampler, w, sd, a.n_events, a.n_pseudo, a.n_null, a.sigma_t, a.sigma_x)
        for w, sd in tqdm(zip(weak, seeds), total=a.n_weak, desc="weak phase scan"))
    T_obs, T_null = np.array([r[0] for r in res]), np.array([r[1] for r in res])

    p, fit = pooled_p(T_null, T_obs)   
    print(f"pooled null ({T_null.size} values): mean {T_null.mean():+.2e}, std {T_null.std():.2e};  "
          f"chi2 fit df = {fit[0]:.2f}, shift = {fit[1]:+.2e}, scale = {fit[2]:.2e}")
    print("median p vs phase:", np.array2string(np.median(p, axis=1), precision=2))
    np.savez(f"{a.out}.npz", sigma_t=a.sigma_t, sigma_x=a.sigma_x, phases=phases, T_obs=T_obs, T_null=T_null, p=p,
             chi2_fit=np.array(fit))
    replot(a, phases, p, T_null.size, a.sigma_t, a.sigma_x)


if __name__ == "__main__":
    main()