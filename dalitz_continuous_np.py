"""
dalitz_continuous.py -- continuous sampling of (u, x1, x2) over the PHYSICAL Dalitz region. No grid, no mask.

Depends only on config (M, mpi, m, Gamma, s, r, x_max); it does NOT import utils (which builds the
grid + mask at import time).

Variables: x1 = s+/M^2, x2 = s-/M^2 (as in utils).  Physical region (inside_dalitz):
    4 mpi^2 <= s+ <= (M - mpi)^2   and   s_minus_min(s+) <= s- <= s_minus_max(s+).

How the points are drawn (exact):
  1. Propose (x1, x2) uniformly in the bounding square [X1_LO, X1_HI]^2 and keep only points inside the
     physical Dalitz region (physical(), exact analytic limits).  No table, no grid.
  2. Accept each kept point with probability f(x1, x2)/f_bound, where
        f = Sigma_ref(x) * (I0 + tag*(C(x) Ic - S(x) Is))
     is the Dalitz marginal of the model (fixed reference shape Sigma_ref = |A(0)|^2 + |Abar(0)|^2),
     evaluated analytically at each proposed point.  (Outside the region the density is zero.)
  3. Time given x: truncated exponential with accept/reject on 1 + tag*(C cos rt - S sin rt), using the
     event's own C(x), S(x).  Returns u = 1 - exp(-s t).
f_bound = margin * (global maximum of Sigma_ref from a continuous optimiser) * (I0 + sqrt(Ic^2+Is^2)),
valid because C^2 + S^2 <= 1.  The sampler raises if f ever exceeds the bound (no silent bias).
"""
import numpy as np
from scipy.optimize import differential_evolution
from config import M, mpi, m, Gamma, s, r, x_max


# ---- model pieces (identical formulas to utils.py) ----
def BW(sv, mm, gamma=147.4 / M):
    return 1 / (M**2 * (sv - mm**2 + 1j * mm * gamma))

def delta(sp):
    return np.arctan(m * Gamma / (sp - m**2))


# ---- exact Dalitz limits (identical to s_minus_min / s_minus_max in utils.py) ----
def s_minus_limits(sp):
    e2 = np.emath.sqrt(sp) / 2
    e3 = (M**2 - sp - mpi**2) / (2 * np.emath.sqrt(sp))
    a, b = np.emath.sqrt(e2**2 - mpi**2), np.emath.sqrt(e3**2 - mpi**2)
    base = (e2 + e3)**2
    return np.real(base - (a + b)**2), np.real(base - (a - b)**2)

X1_LO, X1_HI = 4 * mpi**2 / M**2, (M - mpi)**2 / M**2

def x2_limits(x1):
    lo, hi = s_minus_limits(np.asarray(x1, float) * M**2)
    return lo / M**2, hi / M**2

def physical(x1, x2):
    """Vectorised inside_dalitz()."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    out = np.zeros(x1.shape, dtype=bool)
    ok = (x1 >= X1_LO) & (x1 <= X1_HI)
    lo, hi = x2_limits(x1[ok])
    out[ok] = (x2[ok] >= lo) & (x2[ok] <= hi)
    return out

# Proposal box.  For three equal-mass daughters s+ and s- have the same range, so the physical region lies
# inside [X1_LO, X1_HI] x [X1_LO, X1_HI] (checked numerically in the self-test).  No table, no grid.
def box_proposal(n, rng):
    """n points uniform in the bounding square; physical() decides which are inside the Dalitz region."""
    return (X1_LO + (X1_HI - X1_LO) * rng.random(n),
            X1_LO + (X1_HI - X1_LO) * rng.random(n))


# ---- amplitudes at arbitrary points (same as phase(), lam(), amps() in utils / EMD_permutation_final) ----
def amps_at(i, sp, sm):
    d = np.array([delta(sp), delta(sm), delta(M**2 - sp - sm)], dtype=float)         # (3, n)
    wk = np.array([0.0, 0*i * np.pi/100, 0.0])[:, None]
    l = np.array([np.abs(BW(sp / M**2, m / M)), np.abs(BW(sm / M**2, m / M)),
                  np.abs(BW((M**2 - sp - sm) / M**2, m / M))])
    gh = 3e-2 * 3e-2
    return (np.sum(gh * l * np.exp(1j * (+wk + d)), axis=0),
            np.sum(gh * l * np.exp(1j * (-wk + d)), axis=0))

def CS_at(i, x1, x2):
    a, abar = amps_at(i, x1 * M**2, x2 * M**2)
    lam = abar / a
    den = 1 + np.abs(lam)**2
    return 0*(1 - np.abs(lam)**2) / den, 0*2 * np.imag(lam) / den

def CS_at_mix(i, x1, x2):
    a, abar = amps_at(0, x1 * M**2, x2 * M**2)
    lam = cmath.exp(-1j*i)*abar / a
    den = 1 + np.abs(lam)**2
    return 0*(1 - np.abs(lam)**2) / den, 0*2 * np.imag(lam) / den

def sigma_at(i, x1, x2):
    """Sigma(x; weak phase i) = |A|^2 + |Abar|^2 evaluated at the weak phase i."""
    a, abar = amps_at(i, x1 * M**2, x2 * M**2)
    return np.abs(a)**2 + np.abs(abar)**2

def sigma_ref_at(x1, x2):
    """Fixed reference shape: Sigma at weak phase 0 (== sigma_flat(0.0))."""
    return sigma_at(0.0, x1, x2)


def _time_integrals():
    e, d = np.exp(-s * x_max), s * s + r * r
    I0 = (1 - e) / s
    Ic = (s - e * (s * np.cos(r * x_max) - r * np.sin(r * x_max))) / d
    Is = (r - e * (s * np.sin(r * x_max) + r * np.cos(r * x_max))) / d
    return I0, Ic, Is


# ---- global maximum of Sigma_ref over the physical region (continuous optimiser, no grid) ----
_SIGMA_MAX = {}                                          # cache: weak phase used for Sigma -> bound
def sigma_max(sigma_phase=0.0, margin=1.3):
    """Global maximum of Sigma(x; sigma_phase) over the physical region (continuous optimiser, no grid).
    This only sets the envelope of the rejection step; it does not change the sampled density."""
    key = float(sigma_phase)
    if key not in _SIGMA_MAX:
        def neg_log_sigma(p):                            # p = (x1, v), x2 = lo + v (hi - lo): always physical
            x1 = np.array([p[0]]); lo, hi = x2_limits(x1)
            return -np.log(sigma_at(key, x1, lo + p[1] * (hi - lo))[0] + 1e-300)
        best = -np.inf
        for seed in range(4):
            res = differential_evolution(neg_log_sigma, [(X1_LO, X1_HI), (0.0, 1.0)], seed=seed,
                                         popsize=60, maxiter=400, tol=1e-12, polish=True)
            best = max(best, np.exp(-res.fun))
        _SIGMA_MAX[key] = margin * best
    return _SIGMA_MAX[key]


def make_density(weak_phase, tag, sigma_mode="fixed"):
    """
    sigma_mode = "fixed" : Sigma_ref = Sigma at weak phase 0 for every tested phase (CPV enters only via C, S)
                 "phase" : Sigma evaluated at the weak phase being tested, at each (x1, x2)
    """
    I0, Ic, Is = _time_integrals()
    sigma_phase = 0.0 if sigma_mode == "fixed" else float(weak_phase)
    def f(x1, x2):
        C, S = CS_at(weak_phase, x1, x2)
        return sigma_at(sigma_phase, x1, x2) * (I0 + tag * (C * Ic - S * Is))
    # |C Ic - S Is| <= sqrt(Ic^2+Is^2) because C^2 + S^2 <= 1
    return f, sigma_max(sigma_phase) * (I0 + np.hypot(Ic, Is))


def sample_dalitz(N, f, f_bound, rng):
    got1, got2, n_got, n_prop, eff = [], [], 0, 0, 0.05
    while n_got < N:
        k = int(min(4_000_000, max(2000, 1.5 * (N - n_got) / max(eff, 1e-4))))
        x1, x2 = box_proposal(k, rng)
        ph = physical(x1, x2)                                  # outside the Dalitz region: density is 0
        x1, x2 = x1[ph], x2[ph]
        fv = f(x1, x2)
        if fv.size and fv.max() > f_bound * (1 + 1e-9):
            raise RuntimeError(f"model density exceeds f_bound by {fv.max()/f_bound:.2f}x: raise sigma_max margin")
        acc = rng.random(fv.size) < fv / f_bound
        got1.append(x1[acc]); got2.append(x2[acc]); n_got += int(acc.sum()); n_prop += k
        eff = max(n_got / n_prop, 1e-4)
    return np.concatenate(got1)[:N], np.concatenate(got2)[:N]


def sample_times(C_evt, S_evt, tag, rng):
    N = len(C_evt)
    M_env = 1.0 + np.hypot(C_evt, S_evt)
    Z_trunc = 1.0 - np.exp(-s * x_max)
    t_out = np.empty(N); pending = np.arange(N)
    while pending.size:
        t_prop = -np.log(1.0 - Z_trunc * rng.random(pending.size)) / s
        mod = np.clip(1.0 + tag * (C_evt[pending] * np.cos(r * t_prop) - S_evt[pending] * np.sin(r * t_prop)), 0, None)
        acc = rng.random(pending.size) < mod / M_env[pending]
        t_out[pending[acc]] = t_prop[acc]; pending = pending[~acc]
    return 1.0 - np.exp(-s * t_out)


def sample_events_continuous(N, weak_phase, sigma, tag, rng, sigma_mode="fixed"):
    """N events as columns [u, x1, x2]; x1, x2 continuous over the physical Dalitz region.
    sigma_mode: "fixed" (Sigma at weak phase 0) or "phase" (Sigma at the tested weak phase)."""
    f, bound = make_density(weak_phase, tag, sigma_mode)
    x1, x2 = sample_dalitz(N, f, bound, rng)
    C_evt, S_evt = CS_at(weak_phase, x1, x2)
    tag_column = tag*np.ones(len(x1))
    return np.column_stack([sample_times(C_evt, S_evt, tag, rng), x1, x2, tag_column])

if __name__ == "__main__":

    rng = np.random.default_rng(42)
    """
    ev_B    = sample_events_continuous(2000, 75, +1, rng)
    ev_Bbar = sample_events_continuous(2000, 75, -1, rng)
    events = np.concatenate([ev_B, ev_Bbar], axis = 0)
    np.savez("events_CPV.npz",  tau = events[:,0], s12 = events[:, 1], s13 = events[:, 2], tag = events[:, 3])
    events = np.load("events_CPV.npz", allow_pickle=True)
    tags = events["tag"]
    """

    """
    weakphases = [0, 75, 120, 100]

    events = []
    for i in weakphases:
        ev_B    = sample_events_continuous(2000, i, +1, rng)
        ev_Bbar = sample_events_continuous(2000, i, -1, rng)
        events = np.concatenate([ev_B, ev_Bbar], axis = 0)
        np.savez(f"test_events_{i}.npz",  tau = events[:,0], s12 = events[:, 1], s13 = events[:, 2], tag = events[:, 3])
        print("Saved")
        

    
    mask_0 = tags == 1
    mask_bar = tags == -1
    
    tau = events["tau"]                                   # all events of the dataset, before the tag masks
    ev_B = np.column_stack([tau[mask_0],   events["s12"][mask_0],   events["s13"][mask_0]])
    ev_Bbar = np.column_stack([tau[mask_bar], events["s13"][mask_bar], events["s12"][mask_bar]])
    print(ev_B.shape, ev_Bbar.shape)
    """
