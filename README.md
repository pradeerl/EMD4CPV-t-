Install all dependencies with pip install -r requirements.txt.
Scripts of interest can be found in "scripts" folder. 

Run EMD_permutation_continuous.py (EMD) or MaxLikelihood.py (Neyman-Pearson) to perform scan across 0 to 2*pi for gamma_3 in toy model. Other phases follow the same shape so we aren't interested in showing all but if required alter changing phase in dalitz_continuous.py (EMD) or dalitz_continuous_np.py (Neyman-Pearson).

EMD_permutation_continuous.py and MaxLikelihood.py takes arguments --n_events (number of events in a dataset, default = 500), --n_weak (number of weak phases to scan through, default = 20), --out_null (output file to save null distribution), --out_obs (output file to save test statistic distribution), --n_nulls (size of null distribution). 

Sample command: python EMD_permutation_continuous.py --n-events 2000 --n-weak 50 --out-null EMDnull2000.npy --out-obs EMDobs2000.npy

Run energy_test_toy.py to perform same scan for Energy Test Statistic. The same script can be run with --plot-only to plot graphs comparing all 3 statistics without performing energy scan again. The output here is an npz file with both the null and the test statistic. Specifying the EMD and NP files to plot will keep it from plotting all the phases on the same plot. Run EMD_permutation_continuous.py (EMD) and MaxLikelihood.py (Neyman-Pearson scans) and make sure those files are available to load before trying to plot comparison of all three for one phase.

Sample command: python energy_test_toy.py --n_events 2000 --n_weak 50 --out ETnull2000  --n-pseudo 100 --emd g3=T_null_all_g3_cont.npy,T_obs_all_g3_cont.npy --np g3=NP_null_g3.npy,NP_cpv_g3.npy

Generate Laura++ data with generate.py. Mention --n-events and channel to generate dataset of your desired size. Example of how to plot fits for given real_fit_dist_{i}.npz file (i usually refers to channel but alter file names as you see fit):
    from fit_pvalue_git import *
    real = np.load(f"real_fit_dist_{i}.npz", allow_pickle = True)
    real_null = real["T_null_j"]
    real_obs = real["T_obs"]
    r = fit_pvalue(T_null = real_null, T_obs = np.median(real_obs), stat = "EMD", plot = f"fit_emd_{i}.png")

This fit may also be run with stat = "Energy" for energy test fits.

The compare_sensitivity_sig.py script plots median p-value and significance comparing energy test and emd performance. It takes arguments of the events file (.npz) to be compared, --mirror(for b0, bs, d0)/--no-mirror (for b0_3pi), --n (list of dataset sizes to compare, default = [100, 250, 500]). Can also select range of --tune-grid and --tune-grid-x by inputting list of values to try for each possible configuration of (sigma_t, sigma_x).

Sample command: 
python generate.py b0_3pi --n-events 10000
python compare_sensitivity_sig.py --events events_b0.npz --mirror --sigma-t 0.3 --sigma-x 0.2
