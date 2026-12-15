import matplotlib.pyplot as plt
import matplotlib
from tqdm import tqdm
import numpy as np
from scipy.integrate import quad
import random
import pandas as pd
from multiprocess import Pool
import ot
import ot.plot
import time
import cmath
from utils import *
from config import *
from joblib import Parallel, delayed
import argparse
from scipy.stats import rankdata

n_null = 500            
w_dalitz = 1

start_time = time.perf_counter()

rng = np.random.default_rng(42)

def events_to_weights(events):
    w = np.ones(len(events))/len(events)
    return w / w.sum()


def run_one_dataset(seed_master, ev_B, ev_Bbar):
    rng_j = np.random.default_rng(seed_master)
    t_B    = ev_B[:,0]
    t_Bbar = ev_Bbar[:,0]
    wL_B    = np.exp(Gamma * t_B);    wL_B    /= wL_B.sum()
    wL_Bbar = np.exp(Gamma * t_Bbar); wL_Bbar /= wL_Bbar.sum()
    
    pool = np.concatenate([ev_B, ev_Bbar], axis=0)
    n_w, n_wbar = len(ev_B), len(ev_Bbar)
    n_pool = n_w + n_wbar

    du  = np.subtract.outer(pool[:, 0], pool[:, 0])
    dx1 = np.subtract.outer(pool[:, 1], pool[:, 1])
    dx2 = np.subtract.outer(pool[:, 2], pool[:, 2])
    D_pool = du**2 + w_dalitz**2 * (dx1**2 + dx2**2)
    D_pool /= D_pool.max()

    w_B, w_Bb = np.ones(n_w) / n_w, np.ones(n_wbar) / n_wbar
    idx_B, idx_Bb = np.arange(n_w), np.arange(n_w, n_pool)

    T_obs = ot.emd2(w_B, w_Bb, D_pool[np.ix_(idx_B, idx_Bb)])

    T_null = np.zeros(n_null)
    for k in tqdm(range(n_null), desc = "Building Null"):
        perm = rng_j.permutation(n_pool)
        T_null[k] = ot.emd2(w_B, w_Bb, D_pool[np.ix_(perm[:n_w], perm[n_w:])])
    return T_obs, T_null


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--channel', action = "store", dest = "channel", help = "Store channel to be generated")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                    help="mirror Bbar (s12 <-> s13): for Laura++ data; use --no-mirror for toy data")
    args = parser.parse_args()
    
    events = np.load(args.input, allow_pickle=True)
    channel = args.channel
    master_seed = np.random.SeedSequence(42)
    seeds       = master_seed.spawn(1)
    seed_int   = [int(s.generate_state(1)[0]) for s in seeds][0]


    tags = events["tag"]



    mask_0 = tags == 1
    mask_bar = tags == -1
    
    tau = events["tau"]                                  
    rng = np.random.default_rng(seed_int)
    ev_B = np.column_stack([tau[mask_0],   events["s12"][mask_0],   events["s13"][mask_0]])
    if args.mirror:
        ev_Bbar = np.column_stack([tau[mask_bar], events["s13"][mask_bar], events["s12"][mask_bar]])
    else:
        ev_Bbar = np.column_stack([tau[mask_bar], events["s12"][mask_bar], events["s13"][mask_bar]])
    
    results = run_one_dataset(seed_int, ev_B, ev_Bbar)
    
    np.savez(
        args.output,
        T_obs=results[0],
        T_null_j=results[1]
    )
    
    print("Saved.")

    end_time = time.perf_counter()
    run_time = end_time - start_time

    print(f"Time taken : {run_time:.6f} s")
