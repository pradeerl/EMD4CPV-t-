import argparse
import csv
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
import ot
from joblib import Parallel, delayed
from tqdm import tqdm

from sensitivity_plots import significance, plot_significance

NAMES = ("EMD", "Energy")
m_B = 5.2796                       
sig_x_default = 0.2                 
w_dalitz = 1
numItermax = 10000000
# ----------------------------------------------------------------------------- data
def load_events(path, mirror):
    """B and Bbar as (N, 3) arrays [tau, s12, s13]; Bbar mirrored (s12 <-> s13) if requested."""
    events = np.load(path, allow_pickle=True)
    tags = events["tag"]

    mask_0 = tags == 1
    mask_bar = tags == -1
    
    tau = events["tau"]                                   # all events of the dataset, before the tag masks
    rng = np.random.default_rng(42)
    ev_B = np.column_stack([tau[mask_0],   events["s12"][mask_0],   events["s13"][mask_0]])
    if mirror:
        ev_Bbar = np.column_stack([tau[mask_bar], events["s13"][mask_bar], events["s12"][mask_bar]])
    else:
        ev_Bbar = np.column_stack([tau[mask_bar], events["s12"][mask_bar], events["s13"][mask_bar]])
    
    return ev_B, ev_Bbar

def default_sigma_x(B, Bbar):
    in_x_units = max(B[:, 1:].max(), Bbar[:, 1:].max()) <= 1.0
    return sig_x_default / m_B ** 2 if in_x_units else sig_x_default


def pseudo_experiments(B, Bbar, n, n_sets, rng):
    #H0 (shuffled labels) and H1 (true labels): two lists of (sample_B, sample_Bbar) with n events each.
    pool = np.concatenate([B, Bbar])
    h0, h1 = [], []
    for _ in range(n_sets):
        p = rng.permutation(len(pool))
        h0.append((pool[p[:n]], pool[p[n:2 * n]]))
        h1.append((B[rng.choice(len(B), n, replace=False)], Bbar[rng.choice(len(Bbar), n, replace=False)]))
    return h0, h1

def T_from_labels(K, Z):
    # Optimisation trick by computing kernel sums for all permutations at once
    n, N = K.shape[0], int(Z[:, 0].sum())
    M = n - N
    kv = K.sum(axis=1)
    q = np.einsum("ij,ij->j", Z, K @ Z)            # sum over A x A (diagonal included)
    s = kv @ Z                                     # sum over A x all
    qb = kv.sum() - 2 * s + q                      # sum over Bbar x Bbar
    cross = s - q                                  # sum over A x Bbar
    return (q - N) / (2 * N * (N - 1)) + (qb - M) / (2 * M * (M - 1)) - cross / (N * M)


def _T_grid(B, Bbar, grid_t, grid_x):
    #T of ONE pseudo-experiment (B, Bbar) for every (sigma_t, sigma_x); squared distances computed once.
    ev = np.vstack([B, Bbar])[:, :3]
    z = np.zeros((len(ev), 1))
    z[:len(B)] = 1.0
    du2 = (ev[:, 0][:, None] - ev[:, 0][None, :]) ** 2
    dx2 = cdist(ev[:, 1:3], ev[:, 1:3], "sqeuclidean")
    K = np.empty_like(du2)
    out = np.empty((len(grid_t), len(grid_x)))
    for j, sx in enumerate(grid_x):
        for i, st in enumerate(grid_t):
            np.exp(-0.5 * (du2 / st**2 + dx2 / sx**2), out=K)
            out[i, j] = T_from_labels(K, z)[0]
    return out


def tune_sigmas(B, Bbar, n, grid_t, grid_x, n_tune, seed, path="sigma_scan.png"):
    """
    Pick (sigma_t, sigma_x) from the events themselves.  H0: n_tune pseudo-experiments with shuffled labels; H1:
    n_tune with the true labels (both from `pseudo_experiments`, n events per sample).  For every grid point
        d = (mean T_H1 - mean T_H0) / std T_H0
    (null standard deviations by which T moves; proportional to the significance); the best pair maximises d.
    B, Bbar must be a tuning subset that the final evaluation does not reuse, otherwise the chosen sigmas are
    tuned on the very events they are then tested on.  Returns best_t, best_x.
    """
    grid_t, grid_x = np.asarray(grid_t, float), np.asarray(grid_x, float)
    h0, h1 = pseudo_experiments(B, Bbar, n, n_tune, np.random.default_rng(seed))
    jobs = h0 + h1                                                    # every job gets its own, different events
    res = Parallel(n_jobs=-1, backend="loky")(
        delayed(_T_grid)(b, bb, grid_t, grid_x) for b, bb in tqdm(jobs, desc="sigma_t, sigma_x scan"))
    T = np.array(res)                                                 # (2 n_tune, n_t, n_x)
    T0, T1 = T[:n_tune], T[n_tune:]
    score = (T1.mean(axis=0) - T0.mean(axis=0)) / T0.std(axis=0, ddof=1)
    it, ix = np.unravel_index(np.argmax(score), score.shape)

    print("d = (<T>_H1 - <T>_H0) / std_H0   (rows: sigma_t, columns: sigma_x)")
    print("sigma_t \\ sigma_x " + "".join(f"{x:9.3g}" for x in grid_x))
    for i, st in enumerate(grid_t):
        print(f"{st:15.3g} " + "".join(f"{score[i, j]:9.2f}" for j in range(len(grid_x))))
    print(f"best: sigma_t = {grid_t[it]:g}, sigma_x = {grid_x[ix]:g}  (d = {score.max():.2f})")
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
    ax.set_xticklabels([f"{x:.3g}" for x in grid_x], rotation=45)
    ax.set_yticks(range(len(grid_t)))
    ax.set_yticklabels([f"{t:.3g}" for t in grid_t])
    ax.set_xlabel(r"$\sigma_x$ (units of the Dalitz columns)")
    ax.set_ylabel(r"$\sigma_t$ (units of the time column)")
    fig.colorbar(im, ax=ax).set_label(r"$(\langle T\rangle_{H_1}-\langle T\rangle_{H_0})/\sigma_{H_0}$")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    """
    return float(grid_t[it]), float(grid_x[ix])


def scaled_grids(B, Bbar, grid_t, grid_x):
    """
    The default grids are written for the continuous-sampler units (u = 1 - exp(-s t) <= 1, x = s/M^2 <= 1).
    Laura++ files store raw tau and s in GeV^2, so multiply the grids by std(tau) and m_B^2 respectively.
    """
    ev = np.vstack([B, Bbar])
    t_scale = 1.0 if ev[:, 0].max() <= 1.0 else float(ev[:, 0].std())
    x_scale = 1.0 if ev[:, 1:].max() <= 1.0 else m_B ** 2
    return np.asarray(grid_t, float) * t_scale, np.asarray(grid_x, float) * x_scale


def split_tuning(B, Bbar, fraction, rng):
    #Random hold-out: (tuning B, tuning Bbar, evaluation B, evaluation Bbar).
    iB, iBb = rng.permutation(len(B)), rng.permutation(len(Bbar))
    kB, kBb = int(fraction * len(B)), int(fraction * len(Bbar))
    return B[iB[:kB]], Bbar[iBb[:kBb]], B[iB[kB:]], Bbar[iBb[kBb:]]

def emd_stat(B, Bbar):
    cost = cdist(B, Bbar, "sqeuclidean")
    w_B, w_Bb = np.ones(len(B)) / len(B), np.ones(len(Bbar)) / len(Bbar)
    T_obs = ot.emd2(w_B, w_Bb, cost, numItermax = numItermax)
    return T_obs

def _scaled(X, sigma_t, sigma_x):
    # Divide columns [t, x1, x2] by [sigma_t, sigma_x, sigma_x] so the kernel is exp(-0.5 |d|^2).
    X = np.asarray(X, float)
    return X / np.concatenate([[sigma_t], np.full(X.shape[1] - 1, sigma_x)])


def energy_stat(B, Bbar, sigma_t, sigma_x):
    #Time-dependent energy test T (no diagonal terms); null mean ~ 0.
    A, Ab = _scaled(B, sigma_t, sigma_x), _scaled(Bbar, sigma_t, sigma_x)
    N, Nbar = len(A), len(Ab)

    # Compute the cost matrices (scaled euclidean distance in (t, x1, x2))
    cost = cdist(A, Ab, "euclidean")
    cost_B0 = cdist(A, A, "euclidean")
    cost_B0bar = cdist(Ab, Ab, "euclidean")

    TT = np.exp(-0.5 * cost_B0[np.triu_indices(N, 1)] ** 2)
    TbarTbar = np.exp(-0.5 * cost_B0bar[np.triu_indices(Nbar, 1)] ** 2)
    TTbar = np.exp(-0.5 * cost ** 2)

    return (1 / (N * (N - 1))) * TT.sum() + (1 / (Nbar * (Nbar - 1))) * TbarTbar.sum() \
        - (1 / (N * Nbar)) * TTbar.sum()


def both_statistics(task):
    B, Bbar, sigma_t, sigma_x = task
    return emd_stat(B, Bbar), energy_stat(B, Bbar, sigma_t, sigma_x)


def evaluate(experiments, sigma_t, sigma_x, workers):
    tasks = [(B, Bbar, sigma_t, sigma_x) for B, Bbar in experiments]
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(both_statistics, tasks)
    else:
        out = [both_statistics(t) for t in tasks]
    return dict(zip(NAMES, np.array(out).T))


# ----------------------------------------------------------------------------- metrics
def power(t0, t1, alpha):
    p = float(np.mean(t1 > np.quantile(t0, 1 - alpha)))
    return p, float(np.sqrt(p * (1 - p) / len(t1)))

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", help=".npz with tag, tau, s12, s13")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                    help="mirror Bbar (s12 <-> s13): for Laura++ data; use --no-mirror for toy data")
    ap.add_argument("--n", type=int, nargs="+", default=[100, 250, 500], help="events per sample")
    ap.add_argument("--n-sets", type=int, default=150, help="pseudo-experiments per hypothesis and n")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--sigma-x", type=float, default=None,
                    help="energy-test Dalitz scale. Default: 0.2 GeV^2 (the script's value) if s12, s13 are in GeV^2, "
                         "or 0.2/m_B^2 = %.4f if they are stored as x = s/M^2 (all values <= 1)" % (0.2 / m_B ** 2))
    ap.add_argument("--sigma-t", type=float, default=None, help="energy-test time scale (script: 1)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="output directory (default: sensitivity_<file name>)")
    ap.add_argument("--tune-grid", type=float, nargs="*", default=[0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 5.0])
    ap.add_argument("--tune-n", type=int, default=40, help="pseudo-experiments per hypothesis in the sigma scan")
    ap.add_argument("--tune-fraction", type=float, default=0.3,
                    help="fraction of the events held out to choose the sigmas (not reused in the evaluation)")
    ap.add_argument("--tune-grid-x", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4,5.0])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    B, Bbar = load_events(a.events, a.mirror)
    out = a.out or "sensitivity_" + os.path.splitext(os.path.basename(a.events))[0]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    print(f"{a.events}: {len(B)} B, {len(Bbar)} Bbar")

    if a.sigma_t is None or a.sigma_x is None:                 # 1. choose sigma_t, sigma_x on a hold-out subset
        B_tune, Bbar_tune, B, Bbar = split_tuning(B, Bbar, a.tune_fraction, rng)
        n_tune_ev = min(max(a.n), len(B_tune), len(Bbar_tune))
        if min(len(B), len(Bbar)) < max(a.n):
            raise SystemExit(f"only {min(len(B), len(Bbar))} events per tag left for evaluation after the hold-out; "
                             f"lower --tune-fraction or --n")
        grid_t, grid_x = scaled_grids(B_tune, Bbar_tune, a.tune_grid, a.tune_grid_x)
        if a.sigma_t is not None:
            grid_t = [a.sigma_t]
        if a.sigma_x is not None:
            grid_x = [a.sigma_x]
        print(f"tuning on {len(B_tune)} B + {len(Bbar_tune)} Bbar held-out events, {n_tune_ev} events per sample; "
              f"{len(B)} B + {len(Bbar)} Bbar remain for the evaluation")
        a.sigma_t, a.sigma_x = tune_sigmas(B_tune, Bbar_tune, n_tune_ev, grid_t, grid_x, a.tune_n, a.seed + 1000,
                                           os.path.join(out, "sigma_scan.png"))
    print(f"energy sigma_t = {a.sigma_t:g}, sigma_x = {a.sigma_x:g}")

    rows, raw, results = [], {}, {}
    for n in a.n:
        h0_sets, h1_sets = pseudo_experiments(B, Bbar, n, a.n_sets, rng)
        h0 = evaluate(h0_sets, a.sigma_t, a.sigma_x, a.workers)
        h1 = evaluate(h1_sets, a.sigma_t, a.sigma_x, a.workers)
        sig = {name: significance(h0[name], h1[name]) for name in NAMES}
        results[n] = {}
        for name in NAMES:
            p_pow, p_pow_err = power(h0[name], h1[name], a.alpha)
            Z = sig[name]["Z"]
            results[n][name] = dict(p=sig[name]["p"], Z=Z, Z_floor=sig[name]["Z_floor"])
            rows.append(dict(n=n, statistic=name, median_p=float(np.median(sig[name]["p"])), median_Z=float(np.median(Z)),
                             Z_16=float(np.percentile(Z, 16)), Z_84=float(np.percentile(Z, 84)), null_model=sig[name]["model"],
                             power=p_pow, power_err=p_pow_err))
            raw[f"n{n}_H0_{name}"], raw[f"n{n}_H1_{name}"] = h0[name], h1[name]
            raw[f"n{n}_p_{name}"], raw[f"n{n}_Z_{name}"] = sig[name]["p"], Z
        print(f"n = {n} done", flush=True)

    subtitle = rf"{os.path.basename(a.events)} · {a.n_sets} pseudo-experiments per hypothesis · bands: $\pm 1 \sigma$"
    plot_significance(results, a.n, subtitle, os.path.join(out, f"significance_vs_n.png"))
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(out, "raw_statistics.npz"), **raw)

    print(f"\n{'median Z [16, 84]':<20}" + "".join(f"{'n=%d' % n:>20}" for n in a.n))
    for name in NAMES:
        cells = [next(r for r in rows if r["n"] == n and r["statistic"] == name) for n in a.n]
        print(f"{name:<20}" + "".join(f"{'%.1f [%.1f, %.1f]' % (c['median_Z'], c['Z_16'], c['Z_84']):>20}" for c in cells))
    print(f"\nplots and tables in {out}/")


if __name__ == "__main__":
    main()