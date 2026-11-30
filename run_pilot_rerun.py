# -*- coding: utf-8 -*-
"""
run_pilot_rerun.py
==================
Re-runs the pilot comparison of existing PU methods (simulation_study_main_*)
with 10 runs per setting and these changes:

    * SAR-EM off (run it separately; take it from the earlier runs meanwhile)
    * NTC-tMI also reported as classify-and-count (share with score > 0.5)
    * KM2 run on the one-dimensional NTC score instead of the 100 raw features,
      on subsamples of 1,000 unlabelled and 500 labelled people (2 repeats)
    * Modified logistic regression allowed 1,000 iterations; convergence recorded
    * EHR-PUL off (it needs a prior value of prevalence)

With --stable, the data also get a stable-prevalence grouping feature (5 random
groups, recording 30-70% of true cases, 50% on average) and a holdout of 10,000
people with 90% of true cases recorded, and StableSeverityPUL is run as well
(see run_simulation, section 6). Every method is fitted on these data.

Grid (as in the pilot)
    n = 50,000 train + 50,000 test : prevalence 3% and 10%, b = 1.0 and 1.5
    n = 200,000 train + 200,000 test : prevalence 3%, b = 1.0 and 1.5
    regimes SCAR, SAR, SAR2; 100 predictors; half of true cases recorded (c = 0.5)
    seeds 100-109 (100-102 reproduce the pilot's data)

Usage
    python run_pilot_rerun.py --out results/pilot_rerun.csv --jobs 2
    python run_pilot_rerun.py --stable --out results/pilot_newmethod.csv --jobs 2
    python run_pilot_rerun.py --stable --fixed-grid --out results/pilot_newmethod_fixedgrid.csv --jobs 2

With --fixed-grid, StableSeverityPUL searches 20 evenly spaced candidates set
by the true prevalence instead of multiples of the best group's recorded rate:
1-10% when the truth is 3%, 3-30% when it is 10%.
Rerunning the same command skips runs already in the file.
"""
import argparse
import os
import time
import warnings

import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

SEEDS = range(100, 110)
FIXED = dict(c=0.5, params=100, run_sarem=False, run_ehrpul=False,
             km2_raw=False, km2_max_n=1000, km2_max_comp=500, mlr_max_iter=1000)


def build_jobs():
    jobs = []
    for n, prevs in [(50000, [0.03, 0.10]), (200000, [0.03])]:
        for p in prevs:
            for b in [1.0, 1.5]:
                for regime in ["scar", "sar", "sar2"]:
                    for seed in SEEDS:
                        jobs.append(dict(n_train=n, n_test=n, true_p=p, b=b,
                                         regime=regime, random_state=seed))
    return jobs


def key(d):
    return (int(d["n_train"]), float(d["true_p"]), float(d["b"]), d["regime"], int(d["random_state"]))


FIXED_GRID = {0.03: (0.01, 0.10, 20), 0.10: (0.03, 0.30, 20)}


def run_one(job, stable=False, fixed_grid=False):
    from run_simulations import run_simulation
    t0 = time.time()
    try:
        extra = dict(stable_grid_abs=FIXED_GRID[round(job["true_p"], 2)]) if fixed_grid else {}
        row = run_simulation(**job, **FIXED, run_stable=stable, **extra)
        row["error"] = None
    except Exception as e:
        row = dict(job, error=f"{type(e).__name__}: {e}")
    row["time_s"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pilot_rerun.csv")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--stable", action="store_true",
                    help="add groups and a holdout, and run StableSeverityPUL")
    ap.add_argument("--fixed-grid", action="store_true",
                    help="StableSeverityPUL candidates: 20 evenly spaced values, 1-10%% (truth 3%%) or 3-30%% (truth 10%%)")
    args = ap.parse_args()

    done, cols = set(), None
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = {key(r) for _, r in prev.iterrows()}
        cols = list(prev.columns)
    jobs = [j for j in build_jobs() if key(j) not in done]
    print(f"{len(done)} runs already saved, {len(jobs)} to do", flush=True)

    results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(run_one)(j, args.stable, args.fixed_grid) for j in jobs)
    for i, row in enumerate(results, 1):
        df = pd.DataFrame([row])
        if cols is None:
            cols = list(df.columns)
        df.reindex(columns=cols).to_csv(args.out, mode="a", index=False,
                                        header=not os.path.exists(args.out))
        print(f"[{i}/{len(jobs)}] n={row.get('n_train')} p={row.get('true_p')} b={row.get('b')} "
              f"{row.get('regime')} seed={row.get('random_state')} {row['time_s']}s "
              f"{row.get('error') or ''}", flush=True)


if __name__ == "__main__":
    main()
