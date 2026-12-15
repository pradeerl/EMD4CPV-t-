import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp

import fit_pvalue_git as fp

COLOURS = ("#1f77b4", "#ff7f0e")


def load(path):
    T = np.asarray(np.load(path, allow_pickle=True), float).ravel()
    return T[np.isfinite(T)]


def fit_null(T, band, keys=None):
    """The fitting steps of fit_pvalue: returns best, chi2, shift, scale, curves = (pdf, cdf, sf) of (centre, plus, minus)."""
    shift, scale = T.min() - 0.05 * np.ptp(T), T.std()
    y = (T - shift) / scale
    fit_data = fp.fit_statistic("T", y, keys or fp.DEFAULT_KEYS)[0]
    if not fit_data["key"]:
        raise RuntimeError("no distribution could be fitted")
    i = int(np.argmin(fit_data["chi2"]))
    best, chi2 = fit_data["key"][i], fit_data["chi2"][i]
    curves = fp.fit_dist_w_error(best, y, band=band)
    if curves is None:                                          # refit failed: ML fit, no band
        nan = lambda x: np.full_like(np.asarray(x, float), np.nan)
        curves = tuple(c for f in (fit_data["pdf"][i], fit_data["cdf"][i], fit_data["sf"][i]) for c in (f, nan, nan))
    return best, chi2, shift, scale, (curves[0:3], curves[3:6], curves[6:9])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", default=["T_zero_null_1.npy", "T_seventy_null_1.npy"],
                    help="two .npy files with the null statistics (any shape, flattened)")
    ap.add_argument("--labels", nargs=2, default=None)
    ap.add_argument("--stat", default="EMD", help="x-axis label")
    ap.add_argument("--band", choices=["shift", "covariance"], default="covariance")
    ap.add_argument("--keys", nargs="*", default=None, help="candidate scipy.stats distributions (default: DEFAULT_KEYS)")
    ap.add_argument("--out", default="null_overlay.png")
    ap.add_argument("--legend-size", type=float, default=16)
    ap.add_argument("--font-size", type=float, default=14)
    a = ap.parse_args()
    if len(a.files) != 2:
        raise SystemExit("give exactly two files")

    nulls = [load(f) for f in a.files]
    labels = a.labels or [f.replace(".npy", "") for f in a.files]
    fits = [fit_null(T, a.band, a.keys) for T in nulls]
    for lab, (best, chi2, *_rest) in zip(labels, fits):
        print(f"{lab}: best = {best} (chi2 = {chi2:.1f})")

    lo, hi = min(T.min() for T in nulls), max(T.max() for T in nulls)
    x = np.linspace(lo - 0.03 * (hi - lo), hi + 0.05 * (hi - lo), 800)
    #ks = ks_2samp(*nulls)

    plt.rcParams.update({"font.size": a.font_size, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    fig, axes = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    gammas = ["CPC", "CPV"]
    for T, label, colour, (best, chi2, shift, scale, curves), gamma in zip(nulls, labels, COLOURS, fits, gammas):
        y = (x - shift) / scale
        n = len(T)
        counts, edges = np.histogram(T, bins=50)                  # same 50 bins as the fit
        w = len(T) * np.diff(edges)
        dens, err = counts / w, np.sqrt(counts) / w               # statistical error: plain sqrt(n) per bin
        axes[0].stairs(dens, edges, fill=True, color=colour, alpha=0.15, lw=0)
        axes[0].stairs(dens, edges, color=colour, alpha=0.6, lw=1.0)
        axes[0].errorbar(0.5 * (edges[1:] + edges[:-1]), dens, yerr=err, fmt="none", ecolor=colour, elinewidth=1.0,
                         capsize=2, alpha=0.8)
        axes[1].plot(np.sort(T), 1 - (np.arange(n) + 0.5) / n, ".", ms=2, color=colour, alpha=0.6)
        for ax, (centre, plus, minus), jac in zip(axes, (curves[0], curves[2]), (scale, 1)):
            b0, b1 = plus(y) / jac, minus(y) / jac
            ok = np.isfinite(b0) & np.isfinite(b1)
            if ok.any():
                ax.fill_between(x, np.fmin(b0, b1), np.fmax(b0, b1), where=ok, color=colour, alpha=0.3, lw=0)
        axes[0].plot(x, curves[0][0](y) / scale, color=colour, lw=1.8, label=f"{gamma}")
        axes[1].plot(x, curves[2][0](y), color=colour, lw=1.8)

    axes[0].set_ylabel("Probability Density")
    axes[0].set_xlim(x[0], x[-1])
    axes[0].legend(frameon=False, prop={"size": a.legend_size})
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.1 / max(len(T) for T in nulls), 1.5)
    axes[1].set_ylabel("SF")
    axes[1].set_xlabel(a.stat)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {a.out}")

if __name__ == "__main__":
    main()