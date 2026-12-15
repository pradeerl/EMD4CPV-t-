import csv
import warnings
from contextlib import contextmanager

import numpy as np
import scipy.stats
from scipy.optimize import curve_fit
from scipy.stats import chisquare

DEFAULT_KEYS = ["gamma", "lognorm", "invgauss", "johnsonsu", "skewnorm", "exponnorm",
                "genextreme", "weibull_min", "fatiguelife", "pearson3", "betaprime", "norminvgauss"]

# ----------------------------------------------------------------------------- data
def load_statistic_data(path):
    if path.endswith(".npy"):
        return np.load(path).ravel()
    if path.endswith(".npz"):
        z = np.load(path)
        return np.asarray(z["T_null_j" if "T_null_j" in z else z.files[0]], float).ravel()
    with open(path) as f:
        return np.array(list(csv.reader(f, quoting=csv.QUOTE_NONNUMERIC, delimiter=" "))).flatten()


def _as_array(statistic):
    return load_statistic_data(statistic) if isinstance(statistic, str) else np.asarray(statistic, float)


def distribution_data(statistic):
    #bin_centers, density counts, cdf, sf, min, max of the statistic (50 bins).
    statistic = np.asarray(statistic, float)
    counts, edges = np.histogram(statistic, bins=50, density=True)
    cdf = np.cumsum(counts) / counts.sum()
    return (edges[:-1] + edges[1:]) / 2, counts, cdf, 1 - cdf, statistic.min(), statistic.max()


# ----------------------------------------------------------------------------- fits
def fit_dist(dist_key, data):
    """Maximum-likelihood fit of scipy.stats.<dist_key>.  Returns params, pdf, cdf, sf (functions of x) and chi2."""
    dist = getattr(scipy.stats, dist_key)
    params = dist.fit(data)
    arg, loc, scale = params[:-2], params[-2], params[-1]
    pdf = lambda x: dist.pdf(x, *arg, loc=loc, scale=scale)
    cdf = lambda x: dist.cdf(x, *arg, loc=loc, scale=scale)
    sf = lambda x: dist.sf(x, *arg, loc=loc, scale=scale)

    # chi^2 on 50 bins; expected counts from the fitted cdf, renormalised to the histogram range
    counts, edges = np.histogram(data, bins=50)
    prob = np.diff(cdf(edges))
    chi2, _ = chisquare(counts, len(data) * prob / prob.sum(), ddof=len(arg) + 2)
    return params, pdf, cdf, sf, chi2


def fit_statistic(statistic_key, statistic_data, fit_distribution_keys, plot_details=False):
    
    #Fit every candidate distribution.  Returns fit_data = {'key', 'pdf', 'cdf', 'sf', 'chi2'} (one entry per
    #distribution that could be fitted), then bin_centers, counts, cdf, sf, min, max of the data.
    
    statistic = _as_array(statistic_data)
    fit_data = {'key': [], 'pdf': [], 'cdf': [], 'sf': [], 'chi2': []}
    for key in fit_distribution_keys:
        try:
            _, pdf, cdf, sf, chi2 = fit_dist(key, statistic)
        except Exception:
            continue                                      # this distribution cannot describe the data
        if np.isfinite(chi2):
            for name, value in zip(fit_data, (key, pdf, cdf, sf, chi2)):
                fit_data[name].append(value)

    summary = distribution_data(statistic)
    if plot_details:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bin_centers, counts, stat_cdf, stat_sf, lo, hi = summary
        x = np.linspace(lo, hi, 500)
        fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
        for ax, label, points in zip(axes, ("PDF", "CDF", "SF"), (counts, stat_cdf, stat_sf)):
            ax.plot(bin_centers, points, 'o')
            ax.set_ylabel(label)
            for key, chi2, curve in zip(fit_data['key'], fit_data['chi2'], fit_data[label.lower()]):
                ax.plot(x, curve(x), label=f"{key} (chi2 = {chi2:.1f})")
        axes[0].set_title(statistic_key)
        axes[2].set_xlabel(statistic_key)
        axes[2].set_yscale('log')
        axes[1].legend(frameon=False, fontsize='xx-small')
        fig.tight_layout()
        fig.savefig(plot_details if isinstance(plot_details, str) else f"{statistic_key}_pdf_cdf_sf_fit.pdf", dpi=200)
        plt.close(fig)
    return (fit_data,) + summary


# ----------------------------------------------------------------------------- +-1 sigma band
def _shift_band(dist, name, params, errors, nstd):
    func = getattr(dist, name)
    def at(pars):
        return lambda x: func(np.asarray(x, float), *pars)
    return at(params + nstd * errors), at(params - nstd * errors)


def _covariance_band(dist, name, params, cov, nstd):
    """
    (plus, minus) = f +- nstd*sigma_f(x), sigma_f^2 = J C J^T with J_i = df/dtheta_i (central differences), so the
    parameter correlations are included.  For the sf the band is on log(sf), which keeps it positive in the tail.
    """
    func = dist.logsf if name == "sf" else getattr(dist, name)

    def band(sign):
        def at(x):
            scalar = np.ndim(x) == 0
            x = np.atleast_1d(np.asarray(x, float))
            #with _quiet():
            J = np.empty((len(params), x.size))
            for i, theta in enumerate(params):
                h = 1e-5 * (abs(theta) + 1e-3)
                up, dn = params.copy(), params.copy()
                up[i], dn[i] = theta + h, theta - h
                J[i] = (func(x, *up) - func(x, *dn)) / (2 * h)
            sigma = np.sqrt(np.clip(np.einsum("ix,ij,jx->x", J, cov, J), 0, None))
            out = func(x, *params) + sign * nstd * sigma
            out = np.exp(out) if name == "sf" else out
            return out[0] if scalar else out
        return at
    return band(+1), band(-1)


def fit_dist_w_error(dist_key, data, n_bins=None, nstd=1.0, min_bins=8, band="covariance"):
    # Fit with error bands for pdf, cdf, sf
    assert band in ("shift", "covariance")
    dist = getattr(scipy.stats, dist_key)
    params = fit_dist(dist_key, data)[0]
    n_bins = n_bins or 50

    while n_bins >= min_bins:
        counts, bins = np.histogram(data, bins=n_bins)
        std = np.sqrt(counts * (1 - counts / len(data)))      
        delta_sum = np.sqrt(np.sum(std ** 2))                 
        delta_density = np.sqrt((std / counts) ** 2 + (delta_sum / np.sum(counts)) ** 2)
        counts, bins = np.histogram(data, bins=n_bins, density=True)
        std_pdf = counts * delta_density                      # error of the density
        std_pdf = np.maximum(np.nan_to_num(std_pdf), 1.0 / (len(data) * np.diff(bins)))
        bin_centers = 0.5 * (bins[1:] + bins[:-1])

        try:
            #with _quiet():
            params_opt, cov = curve_fit(lambda x, *p: dist.pdf(x, *p), bin_centers, counts, p0=list(params),
                                            sigma=std_pdf, absolute_sigma=True, maxfev=5000)
            diff = np.sum(np.abs(params_opt - params))
            assert 0.0 < diff <= 50.0                         # the fit diverged, or did not change at all
            errors = np.sqrt(np.diag(cov))
            assert np.all(np.isfinite(errors)) and np.all(np.isfinite(cov))
        except Exception:
            n_bins -= 1
            continue

        out = []
        for name in ("pdf", "cdf", "sf"):
            centre = lambda x, f=getattr(dist, name): f(np.asarray(x, float), *params_opt)
            plus, minus = (_shift_band(dist, name, params_opt, errors, nstd) if band == "shift"
                           else _covariance_band(dist, name, params_opt, cov, nstd))
            out += [centre, plus, minus]
        return tuple(out)
    return None

"""
def get_fit_sf(statistic_path, fit_key):
    #Survival function (a function of x) of the ML fit.  `statistic_path`: data file or array.
    return fit_dist(fit_key, _as_array(statistic_path))[3]


def get_fit_sf_w_error(statistic_path, fit_key, band="shift"):
    #Survival function of the refit with its upper and lower +-1 sigma curves.
    out = fit_dist_w_error(fit_key, _as_array(statistic_path), band=band)
    if out is None:
        raise RuntimeError("fit_dist_w_error failed for " + fit_key)
    return out[6:9]

"""
# ----------------------------------------------------------------------------- p-value driver
def _plot_best(path, T, T_obs, best, chi2, shift, scale, curves, band, stat):
    #plot only the best fit with error bands
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n, Ts = len(T), np.sort(T)
    x = np.linspace(Ts[0] - 0.03 * np.ptp(T), max(Ts[-1], T_obs) + 0.05 * np.ptp(T), 800)
    y = (x - shift) / scale
    p_obs = float(curves[2][0]((T_obs - shift) / scale))
    curves = (curves[0], curves[2])
    
    fig, axes = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    has_band = False
    for ax, name, (centre, plus, minus), jac in zip(axes, ("PDF", "SF"), curves, (scale, 1, 1)):
        lo, hi = plus(y) / jac, minus(y) / jac
        ok = np.isfinite(lo) & np.isfinite(hi)
        if ok.any():
            ax.fill_between(x, np.fmin(lo, hi), np.fmax(lo, hi), where=ok, color="tab:green", alpha=0.35,
                            label=rf"$\pm1\sigma$ band")
            
            has_band = True
        ax.plot(x, centre(y) / jac, color="tab:red", lw=1.5, label=f"{best} (p = {p_obs:.2e})")
        ax.axvline(T_obs, color="k", ls=":", label="T_obs")
        ax.set_ylabel(name)
    frac = (np.arange(n) + 0.5) / n                           # empirical cdf at the sorted null values
    axes[0].hist(T, bins=50, density=True, color="lightgray", label="null")
    axes[1].plot(Ts, 1-frac, ".", ms=2, color="k", label="null")
    axes[1].set_yscale("log")
    axes[1].set_ylim(max(1e-12, min(0.1 / n, p_obs / 3)) if p_obs > 0 else 0.1 / n, 1.5)
    axes[1].set_xlabel(f"{stat}")
    axes[0].set_title(best + ("" if has_band else "   (no valid +-1 sigma band)"))
    axes[0].legend(frameon=False, prop={"size": 16})
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fit_pvalue(T_null, T_obs, stat, fit_distribution_keys=None, plot=None, verbose=True, band="covariance"):
    #Returns a dict: best, chi2 (per distribution), p, p_lo, p_hi, Z, p_emp, n_exceed.
    #plot: file name -> pdf / sf of the null with only the best fit and its band.
    T_null = np.asarray(T_null, float).ravel()
    T_null = T_null[np.isfinite(T_null)]
    shift, scale = T_null.min() - 0.05 * np.ptp(T_null), T_null.std()
    y, y_obs = (T_null - shift) / scale, (T_obs - shift) / scale

    fit_data = fit_statistic("T", y, fit_distribution_keys or DEFAULT_KEYS)[0]
    if not fit_data['key']:
        raise RuntimeError("no distribution could be fitted")
    i_best = int(np.argmin(fit_data['chi2']))
    best, chi2 = fit_data['key'][i_best], fit_data['chi2'][i_best]

    curves = fit_dist_w_error(best, y, band=band)
    if curves is None:                                        # refit failed: ML fit, no band
        nan = lambda x: np.full_like(np.asarray(x, float), np.nan)
        curves = tuple(c for f in (fit_data['pdf'][i_best], fit_data['cdf'][i_best], fit_data['sf'][i_best])
                       for c in (f, nan, nan))
    curves = (curves[0:3], curves[3:6], curves[6:9])          # (pdf, cdf, sf), each (centre, plus, minus)
    sf, sf_plus, sf_minus = curves[2]

    p, p_ends = float(sf(y_obs)), [float(sf_plus(y_obs)), float(sf_minus(y_obs))]
    band_ok = bool(np.all(np.isfinite(p_ends)))               # a shifted parameter set can be invalid
    k = int(np.sum(T_null >= T_obs))
    out = dict(best=best, chi2=dict(zip(fit_data['key'], fit_data['chi2'])), p=p,
               p_lo=min(p_ends + [p]) if band_ok else np.nan, p_hi=max(p_ends + [p]) if band_ok else np.nan,
               Z=float(scipy.stats.norm.isf(p)) if 0 < p < 1 else np.inf, p_emp=(k + 1) / (len(T_null) + 1), n_exceed=k)

    if verbose:
        text = f"[{out['p_lo']:.2e}, {out['p_hi']:.2e}]" if band_ok else "(no valid +-1 sigma band)"
        print(f"best = {best} (chi2 = {chi2:.1f});  p = {p:.3e}  {text}  Z = {out['Z']:.2f};  "
              f"empirical p = {out['p_emp']:.4f} ({k} of {len(T_null)} >= T_obs)"
              + ("  -> EXTRAPOLATION" if k < 10 else ""))
    if plot:
        _plot_best(plot, T_null, T_obs, best, chi2, shift, scale, curves, band, stat)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    g = scipy.stats.gamma(3.0, scale=1e-4)
    for p_true in (1e-2, 1e-3, 1e-4):
        print(f"true p = {p_true:.0e}: ", end="")
        fit_pvalue(g.rvs(500, random_state=rng), g.isf(p_true))