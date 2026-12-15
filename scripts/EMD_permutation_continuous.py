import matplotlib.pyplot as plt
import matplotlib
from tqdm import tqdm
import numpy as np
import argparse
import time
import ot
from joblib import Parallel, delayed

from config import *                                  
from dalitz_continuous import *

start_time = time.perf_counter()

rng = np.random.default_rng(42)


def events_to_weights(events):
    w = np.ones(len(events))/len(events)
    return w / w.sum()


def emd_between(events_a, events_b, weights_a, weights_b, w_dalitz=1.0):

    #Extract variables from events
    du  = np.subtract.outer(events_a[:, 0], events_b[:, 0])
    dx1 = np.subtract.outer(events_a[:, 1], events_b[:, 1])
    dx2 = np.subtract.outer(events_a[:, 2], events_b[:, 2])

    #Define cost function with euclidean metric
    M = du**2 + w_dalitz**2 * (dx1**2 + dx2**2)
    M /= M.max()

    return float(ot.emd2(weights_a, weights_b, M, numItermax=10_000_000))


def run_one_phase(weak_phase, seed_master):
    rng = np.random.default_rng(seed_master)

    T_obs  = np.zeros(n_pseudo)
    p_vals = np.zeros(n_pseudo)

    #Compute Test Statistic for pseudo experiments
    for j in tqdm(range(n_pseudo), desc = "EMD Calculation"):
        rng_j = np.random.default_rng(rng.integers(0, 2**31))

        # Continuous sampling over the physical Dalitz region.
        ev_B    = sample_events_continuous(N_evt, weak_phase, +1, rng_j)
        ev_Bbar = sample_events_continuous(N_evt, weak_phase, -1, rng_j)

        #Use uniform weights
        w_B    = events_to_weights(ev_B)
        w_Bbar = events_to_weights(ev_Bbar)

        T_obs[j] = emd_between(ev_B, ev_Bbar, w_B, w_Bbar)

        #Permutation null using the same events
        # Convert u back to t for time-flattening before pooling

        if j == n_pseudo - 1:

            t_B    = -np.log1p(-ev_B[:,0])    / s
            t_Bbar = -np.log1p(-ev_Bbar[:,0]) / s

            # Uniform weights
            wL_B    = np.ones(len(ev_B))/len(ev_B)
            wL_Bbar    = np.ones(len(ev_Bbar))/len(ev_Bbar)
            # Resample to flat time before pooling
            idx_B_f    = rng_j.choice(N_evt, N_evt, replace=True, p=wL_B)
            idx_Bbar_f = rng_j.choice(N_evt, N_evt, replace=True, p=wL_Bbar)
            pool = np.concatenate([ev_B[idx_B_f], ev_Bbar[idx_Bbar_f]], axis=0)

            # After flattening, use uniform weights

            w_unif = np.ones(N_evt) / N_evt
            # Compute null
            T_null_j = np.zeros(n_null)
            for k in range(n_null):
                perm = rng_j.permutation(2 * N_evt)
                h1   = pool[perm[:N_evt]]
                h2   = pool[perm[N_evt:]]
                T_null_j[k] = emd_between(h1, h2, w_unif, w_unif)

    return T_obs, T_null_j

if __name__ == "__main__":

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-events", type=int, default=500, help="no. of events to sample")
    ap.add_argument("--n-weak", type=int, default=20, help="no. of weak phases to scan")
    ap.add_argument("--out-null", default="T_null_all_g3_cont.npy", help="null output file (.npy)")
    ap.add_argument("--out-obs", default="T_obs_all_g3_cont.npy", help="observed test statistic output file (.npy)")
    ap.add_argument("--xmax", type = float, default = "10.0", help = "max time")
    ap.add_argument("--n-nulls", type=int, default=500, help="no. of EMDs in null hypothesis")
    a = ap.parse_args()

    x_max  = a.xmax
    N_evt  = a.n_events
    n_null = a.n_nulls
    n_weak = a.n_weak
    n_pseudo = 100
    numItermax  = 1000000

    weak_phases = np.linspace(0, 200, n_weak)

    master_seed = np.random.SeedSequence(42)
    seeds       = master_seed.spawn(n_weak)
    seeds_int   = [int(s.generate_state(1)[0]) for s in seeds]

    results = Parallel(n_jobs=-1, backend="loky")(
        delayed(run_one_phase)(phase_idx, seed_int)
        for phase_idx, seed_int in tqdm(zip(weak_phases, seeds_int), total=n_weak, desc="Weak phase scan"
        )
    )

    T_obs_all     = np.array([r[0] for r in results])
    T_null_all    = np.array([r[1] for r in results])
    np.save(a.out_null,  T_null_all)
    np.save(a.out_obs,  T_obs_all)
    print(T_null_all.shape)
    print("Saved.")

    end_time = time.perf_counter()
    run_time = end_time - start_time

    print(f"Time taken : {run_time:.6f} s")
