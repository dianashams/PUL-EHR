# -*- coding: utf-8 -*-
"""
holdout_validation.py
=====================
Check candidate fits from StableSeverityPUL against a better-recorded
holdout (e.g. higher-quality data centres chosen on criteria unrelated to
the diagnosis), adjusting for a different case mix by stratifying on a few
variables (e.g. age band, sex, deprivation) and standardising to the
training population.

Assumptions
-----------
- People in the same stratum have the same true prevalence in the holdout
  and in the training population.
- The training data represent the target population; the holdout need not.
- The holdout records a larger share of true cases, but not necessarily all.

What the check can say
----------------------
- A fit that predicts fewer cases than the holdout records (implied
  completeness above 100% in some severity band) is too low.
- With `completeness_floor` (a researcher's statement such as "the holdout
  records at least 80% of true cases"), a fit whose implied completeness
  falls below the floor is too high. Without it, too-high fits cannot be
  rejected.

Usage
-----
    std = standardised_rate(strata_train, strata_holdout, s_holdout)
    std["rate"], std["ci_low"], std["coverage"]     # lower bound for pi

    summary, bands = validate_on_holdout(model, X_holdout, s_holdout,
                                         strata_train, strata_holdout,
                                         completeness_floor=0.8)

    # simpler scoring, for a model fitted without groups:
    scores = score_on_holdout(model, X_holdout, s_holdout, completeness_floor=0.8)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def _weighted_intercept(z, w, target, tol=1e-8):
    """Intercept a with sum(w * sigmoid(a + z)) == target; w sums to 1."""
    lo, hi = -30.0, 30.0
    for _ in range(100):
        mid = (lo + hi) / 2
        val = float((w / (1.0 + np.exp(-(mid + z)))).sum())
        if abs(val - target) < tol:
            break
        lo, hi = (mid, hi) if val < target else (lo, mid)
    return mid


def _keys(strata):
    """One label per row from one or several stratifying variables."""
    df = pd.DataFrame(strata).reset_index(drop=True)
    return df.astype(str).agg("|".join, axis=1).to_numpy()


def stratum_weights(strata_ref, strata_holdout, min_n=50):
    """
    Weight for each holdout row so the weighted holdout has the reference
    (training) case mix: (reference share of the stratum) / (holdout share).

    Strata with fewer than `min_n` holdout rows are not used (weight 0).
    Returns (weights, coverage, table); coverage is the share of the
    reference population in strata the holdout covers.
    """
    k_ref, k_h = _keys(strata_ref), _keys(strata_holdout)
    ref_share = pd.Series(k_ref).value_counts(normalize=True)
    h_n = pd.Series(k_h).value_counts()
    table = pd.DataFrame({"ref_share": ref_share, "holdout_n": h_n}).fillna(0.0)
    table["used"] = (table["holdout_n"] >= min_n) & (table["ref_share"] > 0)
    coverage = float(table.loc[table["used"], "ref_share"].sum())
    if coverage == 0:
        raise ValueError("No stratum has enough holdout rows; lower min_n or coarsen the strata.")
    table["weight"] = np.where(table["used"],
                               table["ref_share"] / coverage
                               / (table["holdout_n"] / len(k_h)).replace(0, np.nan), 0.0)
    w = table["weight"].reindex(k_h).fillna(0.0).to_numpy()
    return w, coverage, table


def standardised_rate(strata_ref, strata_holdout, s_holdout, min_n=50):
    """
    Recorded rate in the holdout, directly standardised to the reference case
    mix: sum over strata of (reference share) x (holdout recorded rate).
    Under the assumptions above this is a lower bound for the population
    prevalence (within the covered strata).

    Returns dict: rate, ci_low, ci_high (95%), crude_rate, coverage, table.
    """
    s = np.asarray(s_holdout, dtype=float)
    w, coverage, table = stratum_weights(strata_ref, strata_holdout, min_n)
    k_h = _keys(strata_holdout)
    by = pd.DataFrame({"k": k_h, "s": s}).groupby("k")["s"].agg(["mean", "count"])
    table["holdout_rate"] = by["mean"].reindex(table.index)
    used = table[table["used"]]
    share = used["ref_share"] / coverage
    rate = float((share * used["holdout_rate"]).sum())
    var = float((share ** 2 * used["holdout_rate"] * (1 - used["holdout_rate"])
                 / used["holdout_n"]).sum())
    se = np.sqrt(var)
    return {"rate": rate, "ci_low": max(rate - 1.96 * se, 0.0), "ci_high": rate + 1.96 * se,
            "crude_rate": float(s.mean()), "coverage": coverage,
            "table": table.sort_values("ref_share", ascending=False)}


def validate_on_holdout(model, X_holdout, s_holdout, strata_ref=None, strata_holdout=None,
                        n_bands=5, completeness_floor=None, min_n=50, z_tol=2.0):
    """
    Check every candidate fit of a fitted StableSeverityPUL on the holdout.

    For each candidate pi the holdout intercept is set so that the
    (case-mix standardised) predicted prevalence equals pi, then people are
    split into `n_bands` bands of predicted severity. In each band:
        implied completeness = recorded rate / predicted prevalence.

    A fit is marked
      too_low  if some band records clearly more cases than it predicts
               (recorded - predicted > z_tol standard errors);
      too_high if `completeness_floor` is given and the overall implied
               completeness is below it;
      rising   if implied completeness does not fall from the lowest to the
               highest band (the severity assumption).

    Returns (summary, bands): one row per candidate pi, and one row per
    candidate pi and band.
    """
    X = np.asarray(X_holdout, dtype=float)
    s = np.asarray(s_holdout, dtype=float)
    if strata_ref is not None and strata_holdout is not None:
        w, coverage, _ = stratum_weights(strata_ref, strata_holdout, min_n)
    else:
        w, coverage = np.ones(len(s)), 1.0
    use = w > 0
    X, s, w = X[use], s[use], w[use]
    w = w / w.sum()
    rec_overall = float((w * s).sum())

    summary, bands = [], []
    for fit, in_set in zip(model.fits_, model.profile_["in_95_set"]):
        z = X @ fit["beta"]
        # intercept so that the weighted mean prediction equals pi
        alpha = _weighted_intercept(z, w, fit["pi"])
        f = 1.0 / (1.0 + np.exp(-(alpha + z)))

        edges = np.quantile(z, np.linspace(0, 1, n_bands + 1))
        band = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, n_bands - 1)
        compl, too_low = [], False
        for b in range(n_bands):
            m = band == b
            wb = w[m] / w[m].sum()
            pred, rec = float((wb * f[m]).sum()), float((wb * s[m]).sum())
            n_eff = 1.0 / float((wb ** 2).sum())
            se = np.sqrt(max(pred * (1 - pred), 1e-12) / n_eff)
            c = rec / pred if pred > 0 else np.nan
            compl.append(c)
            too_low |= (rec - pred) > z_tol * se
            bands.append({"pi": fit["pi"], "band": b + 1, "predicted": pred, "recorded": rec,
                          "implied_completeness": c, "n_eff": n_eff})
        overall_c = rec_overall / float((w * f).sum())
        too_high = completeness_floor is not None and overall_c < completeness_floor
        summary.append({
            "pi": fit["pi"], "in_95_set": bool(in_set),
            "implied_completeness": overall_c,
            "top_band_completeness": compl[-1],
            "rising": bool(compl[-1] >= compl[0]),
            "too_low": bool(too_low), "too_high": bool(too_high),
            "passes": bool(not too_low and not too_high),
        })
    summary = pd.DataFrame(summary)
    summary.attrs.update(coverage=coverage, recorded_rate_standardised=rec_overall)
    return summary, pd.DataFrame(bands)


def holdout_predictions(model, fit, X_holdout):
    """
    P(Y=1|x) in the holdout under one candidate fit.

    Model fitted without groups: the training intercept is used as is.
    Model fitted with groups: there is no intercept for a new dataset, so the
    holdout intercept is set to make its predicted prevalence equal the
    candidate pi, i.e. the holdout is assumed to have the same true
    prevalence as the training population.
    """
    z = np.asarray(X_holdout, dtype=float) @ fit["beta"]
    if model.K_ == 1:
        alpha = fit["alpha"][0]
    else:
        alpha = _weighted_intercept(z, np.full(len(z), 1.0 / len(z)), fit["pi"])
    return 1.0 / (1.0 + np.exp(-(alpha + z)))


def score_on_holdout(model, X_holdout, s_holdout, completeness_floor=0.8,
                     top_share=None, top_floor=0.9, z_tol=2.0):
    """
    Score every candidate fit of a StableSeverityPUL on a better-recorded
    holdout, using the holdout labels as the outcome. Works for models
    fitted with or without groups (see holdout_predictions).

    Per candidate pi:
      auc                 discrimination of the holdout labels
      calibration_slope   slope of a logistic regression of the labels on
                          the logit of the predictions (1 = right spread)
      observed_expected   recorded rate / mean prediction in the holdout,
                          i.e. the completeness the fit implies for it
      loglik              log-likelihood of the holdout labels under the
                          predictions (labels treated as the truth, so it
                          peaks where predictions match the *recorded* rate)
      pi_holdout          mean prediction in the holdout

    Two filters, each optional (set its floor / share to None to switch off):

    Overall floor. The holdout records between `completeness_floor` and 100%
    of true cases:  completeness_floor <= observed_expected <= 1.

    Top-band floor. Severe cases are almost fully recorded in the holdout:
    among the `top_share` of holdout people with the highest predicted
    severity, the recorded rate is between `top_floor` and 100% of the
    predicted prevalence (columns top_observed_expected, top_n). Keep
    top_share small (e.g. 0.01-0.05) so the band really holds severe cases.

    Both allow z_tol standard errors of sampling noise in the recorded rate.
    Predictions are conditional on the features, so a different case mix in
    the holdout needs no further adjustment here.
    """
    X = np.asarray(X_holdout, dtype=float)
    s = np.asarray(s_holdout).astype(int)
    rate = float(s.mean())
    se = np.sqrt(rate * (1 - rate) / len(s))
    rows = []
    for fit, in_set in zip(model.fits_, model.profile_["in_95_set"]):
        f = np.clip(holdout_predictions(model, fit, X), 1e-9, 1 - 1e-9)
        lp = np.log(f / (1 - f)).reshape(-1, 1)
        slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp, s).coef_[0][0]
        pred = float(f.mean())
        row = {
            "pi": fit["pi"], "in_95_set": bool(in_set), "pi_holdout": pred,
            "auc": roc_auc_score(s, f), "calibration_slope": slope,
            "observed_expected": rate / pred,
            "loglik": float(np.sum(s * np.log(f) + (1 - s) * np.log(1 - f))),
        }
        too_low = (rate - z_tol * se) > pred
        too_high = False
        if completeness_floor is not None:
            too_high = (rate + z_tol * se) < completeness_floor * pred
        if top_share is not None:
            top = f >= np.quantile(f, 1 - top_share)
            r_top, p_top, n_top = float(s[top].mean()), float(f[top].mean()), int(top.sum())
            se_top = np.sqrt(max(r_top * (1 - r_top), 1e-12) / n_top)
            row.update(top_observed_expected=r_top / p_top, top_n=n_top)
            too_low |= (r_top - z_tol * se_top) > p_top
            too_high |= (r_top + z_tol * se_top) < top_floor * p_top
        row.update(too_low=bool(too_low), too_high=bool(too_high),
                   passes=bool(not too_low and not too_high))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs.update(recorded_rate=rate)
    return out


def recording_ratio_by_band(model, X_train, s_train, X_holdout, s_holdout,
                            edges=(0, 0.5, 0.8, 0.95, 0.99, 1.0)):
    """
    Holdout recording advantage by severity band, without using any
    candidate fit: (holdout recorded rate) / (training recorded rate) among
    people in the same band of the naive severity score. The true-case
    probability cancels, so the ratio estimates how much better the holdout
    records true cases at that severity.

    If the holdout mainly improves recording of mild cases, the ratio should
    be well above 1 in the lower bands and fall towards 1 in the top band.

    edges are quantiles of the pooled severity score; keep the top band
    narrow. Returns one row per band with a 95% interval for the ratio.
    """
    z_tr = np.asarray(X_train, dtype=float) @ model.beta0_
    z_h = np.asarray(X_holdout, dtype=float) @ model.beta0_
    s_tr, s_h = np.asarray(s_train), np.asarray(s_holdout)
    cuts = np.quantile(np.concatenate([z_tr, z_h]), edges)
    rows = []
    for b in range(len(edges) - 1):
        last = b == len(edges) - 2
        m_tr = (z_tr >= cuts[b]) & ((z_tr <= cuts[b + 1]) if last else (z_tr < cuts[b + 1]))
        m_h = (z_h >= cuts[b]) & ((z_h <= cuts[b + 1]) if last else (z_h < cuts[b + 1]))
        k_tr, n_tr, k_h, n_h = s_tr[m_tr].sum(), m_tr.sum(), s_h[m_h].sum(), m_h.sum()
        r_tr, r_h = k_tr / max(n_tr, 1), k_h / max(n_h, 1)
        if k_tr > 0 and k_h > 0:
            ratio = r_h / r_tr
            se_log = np.sqrt(1 / k_h - 1 / n_h + 1 / k_tr - 1 / n_tr)
            lo, hi = ratio * np.exp(-1.96 * se_log), ratio * np.exp(1.96 * se_log)
        else:
            ratio = lo = hi = np.nan
        rows.append({"severity_band": f"{edges[b]:.0%}-{edges[b + 1]:.0%}",
                     "train_n": int(n_tr), "train_rate": r_tr, "holdout_n": int(n_h),
                     "holdout_rate": r_h, "ratio": ratio, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
