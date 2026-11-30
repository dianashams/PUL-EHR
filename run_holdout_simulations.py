# -*- coding: utf-8 -*-
"""
run_holdout_simulations.py
==========================
Simulation study for prevalence estimation without a prior value:

    training : StableSeverityPUL with a stable-prevalence grouping feature
               (latent-severity + stable-subgroup assumptions)
    holdout  : better-recorded data used only to filter the candidate fits,
               assuming severe cases are almost fully recorded there

Design (36 cells x REPS runs)
    recording   (training, holdout) share of true cases recorded:
                (0.4, 0.6) (0.6, 0.75) (0.7, 0.85) (0.8, 0.9)
    prevalence  0.02, 0.05, 0.10
    generator   a_clean            every predictor affects true status
                b_noise            + 3 predictors with no effect
                c_noise_recording  + recording also depends on one of those
                                   3 predictors (weight 0.3 vs 1.0 for severity)

Fixed settings are in CONFIG, MODEL and FILTERS below.

Usage
    python run_holdout_simulations.py --out holdout_sim_results.csv --reps 10 --jobs -1
Results are appended to the CSV after every run; rerunning the same command
skips the runs already in the file.

    from run_holdout_simulations import summarise
    summarise(pd.read_csv("holdout_sim_results.csv"))
"""

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

RECORDING = [(0.4, 0.6), (0.6, 0.75), (0.7, 0.85), (0.8, 0.9)]
PREVALENCE = [0.02, 0.05, 0.10]
GENERATORS = {
    "a_clean":           dict(n_noise=0, extra_recording_weight=0.0),
    "b_noise":           dict(n_noise=3, extra_recording_weight=0.0),
    "c_noise_recording": dict(n_noise=3, extra_recording_weight=0.3),
}
CONFIG = dict(n_train=40000, n_holdout=10000, params=50, b=1.5,
              severity_weight=1.0, n_groups=5, group_spread=0.4)
MODEL = dict(n_candidates=18, grid_low=0.85, grid_high=3.5,   # multiples of the best group's recorded rate
             tol=1e-9, max_iter=150)
# holdout filters: (share of holdout with the highest predicted severity, minimum share recorded there)
FILTERS = {"top5_90": (0.05, 0.90), "top2_95": (0.02, 0.95)}
PRIMARY = "top5_90"

_FILTER_FIELDS = ["n_pass", "pass_min", "pass_max", "pi_mid", "err_mid", "bracket",
                  "n_pass_in_train_range", "pi_anchor", "err_anchor", "mae_anchor"]
COLUMNS = (["c_train", "c_holdout", "true_p", "generator", "rep", "seed",
            "true_prev", "true_prev_holdout", "rate_train", "rate_holdout", "rate_best_group",
            "true_recording_train", "true_recording_holdout", "true_top5_recording_holdout",
            "true_top2_recording_holdout", "true_top5_recording_train",
            "grid_step", "train_lower", "train_upper", "train_best", "train_open_upper",
            "truth_in_train_range", "max_em_iter"]
           + [f"{name}_{k}" for name in FILTERS for k in _FILTER_FIELDS]
           + ["time_s", "error"])


def build_cells():
    cells = []
    for ri, (c_tr, c_ho) in enumerate(RECORDING):
        for pi_, p in enumerate(PREVALENCE):
            for gen in GENERATORS:
                # the three generators share a seed, so they share people and true status
                cells.append(dict(c_train=c_tr, c_holdout=c_ho, true_p=p, generator=gen,
                                  seed_base=100000 + 10000 * ri + 1000 * pi_))
    return cells


def _true_top_recording(part, share):
    """Expected share of true cases recorded among the `share` most severe people."""
    py, pe = part["prob_y"], part["prob_e"]
    top = py >= np.quantile(py, 1 - share)
    return float((py[top] * pe[top]).sum() / py[top].sum())


def run_one(cell, rep):
    from run_simulations import simdata_holdout
    from ehr_pul_stable import StableSeverityPUL
    from holdout_validation import holdout_predictions, score_on_holdout

    row = {k: cell[k] for k in ("c_train", "c_holdout", "true_p", "generator")}
    row.update(rep=rep, seed=cell["seed_base"] + rep, error=None)
    try:
        t0 = time.time()
        d = simdata_holdout(true_p=cell["true_p"], c_train=cell["c_train"],
                            c_holdout=cell["c_holdout"], random_state=row["seed"],
                            **GENERATORS[cell["generator"]], **CONFIG)
        tr, ho = d["train"], d["holdout"]
        truth = float(tr["prob_y"].mean())
        rates = np.array([tr["s"][tr["G"] == k].mean() for k in range(CONFIG["n_groups"])])
        rmax = float(rates.max())
        row.update(
            true_prev=truth,
            true_prev_holdout=float(ho["prob_y"].mean()),
            rate_train=float(tr["s"].mean()),
            rate_holdout=float(ho["s"].mean()),
            rate_best_group=rmax,
            true_recording_train=float(tr["s"][tr["y"] == 1].mean()),
            true_recording_holdout=float(ho["s"][ho["y"] == 1].mean()),
            true_top5_recording_holdout=_true_top_recording(ho, 0.05),
            true_top2_recording_holdout=_true_top_recording(ho, 0.02),
            true_top5_recording_train=_true_top_recording(tr, 0.05),
        )

        grid = np.geomspace(MODEL["grid_low"] * rmax, MODEL["grid_high"] * rmax,
                            MODEL["n_candidates"])
        step = float(grid[1] / grid[0])
        m = StableSeverityPUL(pi_grid=grid, tol=MODEL["tol"], max_iter=MODEL["max_iter"])
        m.fit(tr["X"], tr["s"], tr["G"])
        row.update(
            grid_step=step,
            train_lower=m.pi_lower_, train_upper=m.pi_upper_, train_best=m.pi_best_,
            train_open_upper=int(m.open_upper_),
            truth_in_train_range=int(m.pi_lower_ / step <= truth <= m.pi_upper_ * step),
            max_em_iter=int(max(f["n_iter"] for f in m.fits_)),
        )

        for name, (share, floor) in FILTERS.items():
            sc = score_on_holdout(m, ho["X"], ho["s"], completeness_floor=None,
                                  top_share=share, top_floor=floor)
            ok = sc[sc["passes"]]
            # point estimate that always exists: the candidate whose top-band
            # recorded/predicted ratio is closest to the middle of [floor, 1]
            target = (floor + 1) / 2
            anchor = float(sc.loc[(sc["top_observed_expected"] - target).abs().idxmin(), "pi"])
            out = {"n_pass": len(ok), "pi_anchor": anchor, "err_anchor": anchor / truth - 1}
            if len(ok):
                lo, hi = float(ok["pi"].min()), float(ok["pi"].max())
                mid = float(np.sqrt(lo * hi))
                out.update(pass_min=lo, pass_max=hi, pi_mid=mid, err_mid=mid / truth - 1,
                           bracket=int(lo / step <= truth <= hi * step),
                           n_pass_in_train_range=int((ok["in_95_set"]).sum()))
            fit = m._get(anchor)
            f = holdout_predictions(m, fit, ho["X"])
            out["mae_anchor"] = float(np.abs(f - ho["prob_y"]).mean())
            row.update({f"{name}_{k}": v for k, v in out.items()})

        row["time_s"] = round(time.time() - t0, 1)
    except Exception as e:                      # keep the study running; record the failure
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def summarise(df, filt=PRIMARY):
    """One row per design cell: bias, spread and bracketing for the chosen holdout filter."""
    df = df[df["error"].isna()] if "error" in df else df
    g = df.groupby(["generator", "true_p", "c_train", "c_holdout"])
    out = g.agg(
        runs=("rep", "count"),
        true_top_recording=("true_top5_recording_holdout" if filt == "top5_90"
                            else "true_top2_recording_holdout", "mean"),
        anchor_bias=(f"{filt}_err_anchor", "mean"),
        anchor_sd=(f"{filt}_err_anchor", "std"),
        mid_bias=(f"{filt}_err_mid", "mean"),
        bracket_rate=(f"{filt}_bracket", "mean"),
        no_pass_rate=(f"{filt}_n_pass", lambda x: (x == 0).mean()),
        train_range_covers=("truth_in_train_range", "mean"),
        mae_anchor=(f"{filt}_mae_anchor", "mean"),
    )
    out = out.reset_index()
    naive = (df["rate_holdout"] / df["true_prev"] - 1).groupby(
        [df["generator"], df["true_p"], df["c_train"], df["c_holdout"]]).mean()
    out.insert(6, "naive_holdout_bias", naive.to_numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="holdout_sim_results.csv")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=None, help="run only the first N pending runs")
    args = ap.parse_args()

    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev["c_train"], prev["true_p"], prev["generator"], prev["rep"]))
    jobs = [(c, r) for r in range(args.reps) for c in build_cells()
            if (c["c_train"], c["true_p"], c["generator"], r) not in done]
    jobs = jobs[: args.limit] if args.limit else jobs
    print(f"{len(done)} runs already saved, {len(jobs)} to do", flush=True)

    results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(run_one)(c, r) for c, r in jobs)
    for i, row in enumerate(results, 1):
        pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(args.out, mode="a", index=False,
                                   header=not os.path.exists(args.out))
        print(f"[{i}/{len(jobs)}] {row['generator']} p={row['true_p']} "
              f"c={row['c_train']}/{row['c_holdout']} rep={row['rep']} "
              f"{row.get('time_s', '')}s {row['error'] or ''}", flush=True)


if __name__ == "__main__":
    main()
