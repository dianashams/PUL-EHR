# -*- coding: utf-8 -*-
"""
run_simulations.py
==================
PU learning pilot simulation study.

For each grid condition, run_simulation() fits:
    - Oracle LR (on true y)
    - NTC (LR on s), with KM2 estimate of c
    - PUthreshold (NTC-tMI)
    - PGlin (Gerych et al.)
    - Modified LR (Jaskie, Elkan & Spanias 2019)
    - SAR-EM (optional, slow)
    - EHR-PUL (optional; see ehr_pul.py)

Grids are built with build_grid1/2/3 and run from a notebook, e.g.:
    from run_simulations import _run_safe, build_grid3
    results = Parallel(n_jobs=-1)(delayed(_run_safe)(kw) for kw in build_grid3(10))
Failed runs are stored with the error message and NaN for all metrics.
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")


# ── Imports from PUBiasCalibration ──────────────────────────────────────────
from PUBiasCalibration.Models.threshold import PUthreshold
from PUBiasCalibration.Models.PGlin import PUGerych
from PUBiasCalibration.helper_files.km import km_default

from ehr_pul import EHRPUL


# ═══════════════════════════════════════════════════════════════════════════
# Helper: calibrate intercept so mean(sigmoid(intercept + Xbeta)) == target_p
# ═══════════════════════════════════════════════════════════════════════════
def calibrate_intercept(Xbeta, target_p, tol=1e-4):
    lo, hi = -20.0, 20.0
    for _ in range(200):
        mid = (lo + hi) / 2
        mean_p = (1 / (1 + np.exp(-(mid + Xbeta)))).mean()
        if abs(mean_p - target_p) < tol:
            return mid
        lo, hi = (mid, hi) if mean_p < target_p else (lo, mid)
    return mid


# ═══════════════════════════════════════════════════════════════════════════
# Helper: make beta vector with ‖beta‖ = b
# ═══════════════════════════════════════════════════════════════════════════
def make_beta(params, b=1.0, random_state=99):
    rng = np.random.default_rng(random_state)
    raw = rng.normal(0, 1, params)
    return raw / np.linalg.norm(raw) * b


# ═══════════════════════════════════════════════════════════════════════════
# Helper: KM2 estimator of c
# ═══════════════════════════════════════════════════════════════════════════
def estimate_c_km2(X_train, s_train, max_n=2000, repeat_n=2, random_state=42,
                   max_n_comp=None):
    """KM2 (Ramaswamy et al. 2016). Cost grows steeply with sample size, so the
    unlabelled set is subsampled to max_n and, if max_n_comp is set, the labelled
    set to max_n_comp."""
    rng = np.random.default_rng(random_state)
    X_mixture   = X_train[s_train == 0]
    X_component = X_train[s_train == 1]
    if max_n_comp is not None and len(X_component) > max_n_comp:
        X_component = X_component[rng.choice(len(X_component), max_n_comp, replace=False)]
    needs_sub   = len(X_mixture) > max_n
    n_reps      = repeat_n if needs_sub else 1

    if needs_sub:
        subsamples = [
            X_mixture[rng.choice(len(X_mixture), max_n, replace=False)]
            for _ in range(n_reps)
        ]
    else:
        subsamples = [X_mixture]

    pi_hats, c_hats = [], []
    for X_mix in subsamples:
        try:
            km_result = km_default(X_mix, X_component)
            pi_hat = (1 - s_train.mean()) * km_result[1] + s_train.mean()
            c_hat  = s_train.mean() / pi_hat
            pi_hats.append(pi_hat)
            c_hats.append(c_hat)
        except Exception:
            pass

    if not pi_hats:
        return {"pi_hat": np.nan, "c_hat": np.nan}
    return {
        "pi_hat": np.round(np.mean(pi_hats), 4),
        "c_hat":  np.round(np.mean(c_hats),  4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Data simulation
# ═══════════════════════════════════════════════════════════════════════════
def simdata(n=1000, true_p=0.2, c=0.7, params=10,
            regime="sar", b=1.0, random_state=42):
    """
    Simulate PU learning data with mixed predictor types.

    Feature mix (at least 1 of each type):
        1/10 normal, 1/10 lognormal, 1/10 uniform,
        remainder binary (Bernoulli with random prevalence 5-50%)
        All scaled to mean=0, std=1.

    Parameters
    ----------
    n           : total observations
    true_p      : marginal P(Y=1)
    c           : P(S=1 | Y=1) — labelling probability among positives
    params      : number of features (reconciled after type split)
    regime      : 'scar' | 'sar' | 'sar2'
    b           : signal strength — controls ‖beta‖, hence oracle AUC
    random_state: seed

    Returns
    -------
    X, s, y_true, prob_y, n_label_params, logit_y
    """
    
    np.random.seed(random_state)

    # feature counts
    n_norm    = max(1, params // 10)
    n_unif    = max(1, params // 10)
    n_binary  = max(1, (7 * params) // 10)
    n_lognorm = max(1, params - n_norm - n_binary - n_unif)
    params    = n_norm + n_lognorm + n_unif + n_binary  # reconciled

    # generate
    X_norm    = np.random.normal(0, 1, (n, n_norm))
    X_lognorm = np.exp(np.random.normal(0, 1, (n, n_lognorm)))
    X_unif    = np.random.uniform(-np.sqrt(3), np.sqrt(3), (n, n_unif))
    bp        = np.random.uniform(0.05, 0.5, n_binary)
    X_binary  = np.random.binomial(1, bp, (n, n_binary)).astype(float)
    X         = np.hstack([X_norm, X_lognorm, X_unif, X_binary])

    # scale
    col_std          = X.std(axis=0)
    col_std[col_std == 0] = 1
    X = (X - X.mean(axis=0)) / col_std

    # beta
    beta        = make_beta(params, b=b, random_state=random_state + 100)
    Xbeta       = X @ beta
    intercept_y = calibrate_intercept(Xbeta, true_p)
    logit_y     = intercept_y + Xbeta
    prob_y      = 1 / (1 + np.exp(-logit_y))
    y_true      = np.random.binomial(1, prob_y)

    # labelling mechanism
    n_label_params = max(1, params // 3)

    if regime == "scar":
        prob_c = np.full(n, c)

    elif regime == "sar":
        beta_c  = np.random.normal(0, 0.5, n_label_params)
        betaX_c = X[:, :n_label_params] @ beta_c
        int_c   = calibrate_intercept(betaX_c[y_true == 1], c)
        prob_c  = 1 / (1 + np.exp(-(int_c + betaX_c)))

    elif regime == "sar2":
        beta_c  = np.random.normal(0, 0.5, n_label_params)
        betaX_c = 0.75 * logit_y + 0.25 * X[:, :n_label_params] @ beta_c
        int_c   = calibrate_intercept(betaX_c[y_true == 1], c)
        prob_c  = 1 / (1 + np.exp(-(int_c + betaX_c)))

    else:
        raise ValueError(f"Unknown regime: {regime}")

    s = np.where(y_true == 1, np.random.binomial(1, prob_c), 0)

    return X, s, y_true, prob_y, n_label_params, logit_y



def simdata_groups_holdout(n=1000, n_holdout=10000, true_p=0.2, c=0.5,
                           c_holdout=0.9, params=10, regime="sar", b=1.0,
                           n_groups=5, group_spread=0.4, random_state=42):
    """
    Pilot data (simdata: same features, outcome model and regimes) plus what
    StableSeverityPUL needs:

    - a stable-prevalence grouping feature G: the first n people are put in
      n_groups groups at random (so true prevalence is the same in each), and
      the share of true cases recorded in group k is c * (1 + d * u_k), with
      u_k evenly spaced from -1 to 1 and d = group_spread (reduced if needed
      so the best group stays 0.02 below c_holdout); the average is c;
    - a better-recorded holdout of n_holdout people from the same population,
      where c_holdout of true cases are recorded.

    Recording follows the same regime everywhere ('scar': independent of x;
    'sar': a linear score in the first third of the features; 'sar2': 0.75 x
    the outcome logit + 0.25 x that score); only its intercept differs, set so
    each group and the holdout reach their share of true cases recorded.

    Returns X, s, y, prob_y, n_label_params, logit_y, G, is_holdout
    (the holdout is the last n_holdout rows; its G is -1).
    """
    X, _, y, prob_y, n_lp, logit_y = simdata(
        n=n + n_holdout, true_p=true_p, c=c, params=params, regime=regime,
        b=b, random_state=random_state)
    rng = np.random.default_rng(random_state + 7)
    N = n + n_holdout
    is_h = np.arange(N) >= n

    beta_c = rng.normal(0, 0.5, n_lp)
    score_c = X[:, :n_lp] @ beta_c
    if regime == "scar":
        lin = np.zeros(N)
    elif regime == "sar":
        lin = score_c
    elif regime == "sar2":
        lin = 0.75 * logit_y + 0.25 * score_c
    else:
        raise ValueError(f"Unknown regime: {regime}")

    G = np.full(N, -1)
    G[~is_h] = rng.integers(0, n_groups, n)
    d = max(min(group_spread, (c_holdout - 0.02) / c - 1), 0.0)
    u = np.linspace(-1, 1, n_groups)
    blocks = [(G == k, c * (1 + d * u[k])) for k in range(n_groups)] + [(is_h, c_holdout)]

    s = np.zeros(N, dtype=int)
    for mask, target in blocks:
        if regime == "scar":
            e = np.full(mask.sum(), target)
        else:
            a = calibrate_intercept(lin[mask][y[mask] == 1], target, tol=1e-6)
            e = 1 / (1 + np.exp(-(a + lin[mask])))
        s[mask] = np.where(y[mask] == 1, rng.binomial(1, e), 0)
    return X, s, y, prob_y, n_lp, logit_y, G, is_h


# ═══════════════════════════════════════════════════════════════════════════
# Modified Logistic Regression Jaskie, Elkan & Spanias (2019)
# ═══════════════════════════════════════════════════════════════════════════

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score

class ModifiedLogisticRegression(BaseEstimator, ClassifierMixin):
    """
    Jaskie, Elkan & Spanias (2019) Modified Logistic Regression for PU learning.

    Learns g(x) = 1 / (1 + b² + exp(-w·x)) which caps at c_hat = 1/(1+b²).
    Then recovers f(x) = P(Y=1|x) = g(x) / c_hat.

    Parameters
    ----------
    max_iter : int
        Maximum number of L-BFGS-B iterations.
    tol : float
        Convergence tolerance.
    l2 : float
        L2 regularisation strength on weights w.
    l2_b : float
        L2 regularisation strength on b. Penalises large b (small c_hat),
        encouraging the smallest upper bound consistent with the data.
        Higher values push c_hat toward 1 (less correction).
        Tune this to match your prior on c — e.g. l2_b=1.0 is a moderate
        prior, l2_b=0.1 allows more flexibility.

    Assumes SCAR.
    """

    def __init__(self, max_iter=200, tol=1e-8, l2=1e-4, l2_b=0.1):
        self.max_iter = max_iter
        self.tol      = tol
        self.l2       = l2
        self.l2_b     = l2_b

    def _sigmoid_mlr(self, X, w, b):
        """g(x) = 1 / (1 + b² + exp(-X @ w))"""
        z = np.clip(X @ w, -50, 50)
        return 1.0 / (1.0 + b**2 + np.exp(-z))

    def _neg_log_likelihood(self, params, X, s):
        w = params[:-1]
        b = params[-1]
        g = self._sigmoid_mlr(X, w, b)
        g = np.clip(g, 1e-10, 1 - 1e-10)
        nll  = -np.mean(s * np.log(g) + (1 - s) * np.log(1 - g))
        nll  += 0.5 * self.l2   * np.dot(w, w)   # L2 on weights
        nll  += 0.5 * self.l2_b * b**2            # L2 on b — keeps b small
        return nll

    def _gradient(self, params, X, s):
        w   = params[:-1]
        b   = params[-1]
        g   = self._sigmoid_mlr(X, w, b)
        g   = np.clip(g, 1e-10, 1 - 1e-10)
        n   = len(s)

        # residual from NLL: d/dg of -[s*log(g) + (1-s)*log(1-g)]
        resid = (g - s) / (g * (1 - g))           # (n,)

        # dg/dz where z = X @ w
        dg_dz = g * (1 - g * (1 + b**2))          # (n,)

        # dg/db
        dg_db = -2 * b * g**2                      # (n,)

        # chain rule + regularisation
        grad_w = (resid * dg_dz) @ X / n + self.l2   * w
        grad_b = np.mean(resid * dg_db)            + self.l2_b * b

        return np.append(grad_w, grad_b)

    def fit(self, X, s):
        from scipy.optimize import minimize

        n, p = X.shape

        # initialise b so c_hat ≈ 2 * observed labelling rate
        # (rough guess: true prevalence ≈ 2 * observed rate under c=0.5)
        p_obs  = s.mean()
        c_init = np.clip(p_obs * 2, 0.05, 0.95)
        b0     = np.sqrt(max(1.0 / c_init - 1.0, 0.0))
        w0     = np.zeros(p)
        params0 = np.append(w0, b0)

        result = minimize(
            fun     = self._neg_log_likelihood,
            x0      = params0,
            jac     = self._gradient,
            args    = (X, s),
            method  = "L-BFGS-B",
            bounds  = [(-np.inf, np.inf)] * p + [(0, np.inf)],  # b >= 0
            options = {"maxiter": self.max_iter, "ftol": self.tol}
        )

        self.w_         = result.x[:-1]
        self.b_         = result.x[-1]
        self.c_hat_     = 1.0 / (1.0 + self.b_**2)
        self.converged_ = result.success
        return self

    def predict_proba_s(self, X):
        """Returns g(x) = P(S=1|x) — capped at c_hat."""
        g = self._sigmoid_mlr(X, self.w_, self.b_)
        return np.column_stack([1 - g, g])

    def predict_proba(self, X):
        """Returns f(x) = P(Y=1|x) = g(x) / c_hat."""
        g = self._sigmoid_mlr(X, self.w_, self.b_)
        f = np.clip(g / self.c_hat_, 0, 1)
        return np.column_stack([1 - f, f])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)




# ═══════════════════════════════════════════════════════════════════════════
# Data simulation with a stable-prevalence grouping feature
# ═══════════════════════════════════════════════════════════════════════════
def simdata_groups(n=20000, true_p=0.03,
                   completeness=(0.2, 0.35, 0.5, 0.7, 0.9),
                   params=50, b=1.5, severity_weight=1.0, group_shift=0.3,
                   prevalence_ratio=None, recording="logistic", random_state=42):
    """
    PU data for testing StableSeverityPUL (ehr_pul_stable.py).

    A categorical feature G (len(completeness) groups) shifts recording but
    not the true rate:
      - true prevalence is true_p in every group (or true_p * prevalence_ratio[g]
        when prevalence_ratio is given, to break the assumption on purpose);
      - recording rises with severity z = x'beta and with the group:
            logit e = a_g + severity_weight * standardised z,
        with a_g set so that the share of true cases recorded in group g is
        completeness[g]; recording="step" replaces the smooth curve with two
        levels (low below the median severity of true cases, high above), to
        test a recording shape the model does not assume;
      - the first three features are shifted by group, so groups differ in
        their feature distributions.

    Returns X, s, y_true, prob_y, G, prob_e
    """
    rng = np.random.default_rng(random_state)
    K = len(completeness)
    G = rng.integers(0, K, n)

    n_cont = max(3, params // 3)
    X_cont = rng.normal(0, 1, (n, n_cont))
    X_cont[:, :3] += group_shift * (G[:, None] - (K - 1) / 2)
    bp = rng.uniform(0.05, 0.5, params - n_cont)
    X_bin = rng.binomial(1, bp, (n, params - n_cont)).astype(float)
    X = np.hstack([X_cont, X_bin])
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    beta = make_beta(params, b=b, random_state=random_state + 100)
    z = X @ beta
    ratio = np.ones(K) if prevalence_ratio is None else np.asarray(prevalence_ratio, float)

    logit_y = np.empty(n)
    for k in range(K):
        m = G == k
        logit_y[m] = calibrate_intercept(z[m], true_p * ratio[k], tol=1e-6) + z[m]
    prob_y = 1 / (1 + np.exp(-logit_y))
    y_true = rng.binomial(1, prob_y)

    zs = (z - z.mean()) / z.std()
    prob_e = np.empty(n)
    for k in range(K):
        m = G == k
        pos = y_true[m] == 1
        if recording == "step":
            high = zs[m] > np.median(zs[m][pos])
            lo_, hi_ = 0.0, 5.0
            for _ in range(60):                      # scale k so mean e among cases = target
                k_ = (lo_ + hi_) / 2
                e_ = np.clip(k_ * np.where(high, 1.0, 0.4), 0, 1)
                lo_, hi_ = (k_, hi_) if e_[pos].mean() < completeness[k] else (lo_, k_)
            prob_e[m] = e_
        else:
            lin = severity_weight * zs[m]
            a_k = calibrate_intercept(lin[pos], completeness[k], tol=1e-6)
            prob_e[m] = 1 / (1 + np.exp(-(a_k + lin)))
    s = np.where(y_true == 1, rng.binomial(1, prob_e), 0)

    return X, s, y_true, prob_y, G, prob_e


# ═══════════════════════════════════════════════════════════════════════════
# Data simulation with a better-recorded holdout
# ═══════════════════════════════════════════════════════════════════════════
def simdata_holdout(n_train=40000, n_holdout=10000, true_p=0.03,
                    c_train=0.7, c_holdout=0.9, params=50, b=1.5,
                    severity_weight=1.0, holdout_severity_weight=None,
                    casemix_shift=0.0, n_groups=0, group_spread=0.4,
                    n_noise=0, extra_recording_weight=0.0, random_state=42):
    """
    Training data and a better-recorded holdout from the same outcome model.

    - One outcome model P(Y=1|x) for everyone; its intercept is set so the
      training population has prevalence true_p.
    - Recording rises with severity in both sets; c_train and c_holdout are
      the shares of true cases recorded in each.
      holdout_severity_weight (default: same as severity_weight) sets how
      steeply recording rises with severity in the holdout; a smaller value
      than in training means the holdout gains mostly among mild cases.
    - casemix_shift moves the first three features of the holdout, so the
      holdout has a different case mix (and prevalence) but the same P(Y=1|x).
    - n_groups > 0 adds a stable-prevalence grouping feature to the training
      set: people are assigned to groups at random (same true prevalence),
      and the share of true cases recorded in group k is
          c_train * (1 + d * u_k),  u_k evenly spaced from -1 to 1,
      with d = group_spread, reduced if needed so the best group stays 0.02
      below c_holdout. The average over groups is c_train.
    - n_noise appends predictors with no effect on true status.
    - extra_recording_weight > 0 makes recording also depend on the first
      noise predictor (needs n_noise >= 1), in both sets: a recording driver
      that is unrelated to severity.

    Returns a dict with X, s, y, prob_y, prob_e for "train" and "holdout";
    "train" also has G (group labels) and group_completeness when n_groups > 0.
    """
    if extra_recording_weight and n_noise < 1:
        raise ValueError("extra_recording_weight needs n_noise >= 1.")
    rng = np.random.default_rng(random_state)
    n = n_train + n_holdout
    is_h = np.arange(n) >= n_train

    n_cont = max(3, params // 3)
    X_cont = rng.normal(0, 1, (n, n_cont))
    X_cont[is_h, :3] += casemix_shift
    bp = rng.uniform(0.05, 0.5, params - n_cont)
    X_bin = rng.binomial(1, bp, (n, params - n_cont)).astype(float)
    X = np.hstack([X_cont, X_bin])
    mu, sd = X[~is_h].mean(axis=0), X[~is_h].std(axis=0)   # scale on the training population
    X = (X - mu) / sd

    beta = make_beta(params, b=b, random_state=random_state + 100)
    z = X @ beta
    alpha = calibrate_intercept(z[~is_h], true_p, tol=1e-6)
    prob_y = 1 / (1 + np.exp(-(alpha + z)))
    y = rng.binomial(1, prob_y)

    X_noise = rng.normal(0, 1, (n, n_noise))
    extra = extra_recording_weight * X_noise[:, 0] if extra_recording_weight else np.zeros(n)
    X = np.hstack([X, X_noise])

    # recording targets: one per training group (or one for the whole training set), one for the holdout
    G = np.zeros(n, dtype=int)
    targets = {0: c_train}
    if n_groups > 0:
        G[~is_h] = rng.integers(0, n_groups, n_train)
        d = max(min(group_spread, (c_holdout - 0.02) / c_train - 1), 0.0)
        u = np.linspace(-1, 1, n_groups)
        targets = {k: c_train * (1 + d * u[k]) for k in range(n_groups)}

    zs = (z - z[~is_h].mean()) / z[~is_h].std()
    w_h = severity_weight if holdout_severity_weight is None else holdout_severity_weight
    s = np.zeros(n, dtype=int)
    prob_e = np.zeros(n)
    blocks = [((~is_h) & (G == k), c, severity_weight) for k, c in targets.items()]
    blocks.append((is_h, c_holdout, w_h))
    for mask, c, wgt in blocks:
        lin = wgt * zs[mask] + extra[mask]
        a = calibrate_intercept(lin[y[mask] == 1], c, tol=1e-6)
        e = 1 / (1 + np.exp(-(a + lin)))
        prob_e[mask] = e
        s[mask] = np.where(y[mask] == 1, rng.binomial(1, e), 0)

    out = {}
    for name, mask in (("train", ~is_h), ("holdout", is_h)):
        out[name] = {"X": X[mask], "s": s[mask], "y": y[mask], "prob_y": prob_y[mask],
                     "prob_e": prob_e[mask]}
    if n_groups > 0:
        out["train"]["G"] = G[~is_h]
        out["train"]["group_completeness"] = [targets[k] for k in range(n_groups)]
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Core simulation function
# ═══════════════════════════════════════════════════════════════════════════
def run_simulation(n_train=1000, n_test=1000,
                   true_p=0.050, c=0.5, params=50,
                   regime="scar", b=1.0,
                   run_sarem=False, run_ehrpul=True, ehr_prior_mult=1.0,
                   mlr_max_iter=1000, km2_raw=True,
                   km2_max_n=1000, km2_max_comp=500,
                   run_stable=False, n_holdout=10000, c_holdout=0.9,
                   n_groups=5, group_spread=0.4,
                   stable_grid=(0.85, 3.5, 18), stable_grid_abs=None, stable_max_iter=150,
                   stable_filter=(0.05, 0.90),
                   random_state=42):
    """
    Single simulation run. Returns a flat dict row.

    EHR-PUL uses prior_mean = true_p * ehr_prior_mult. Its overall prevalence
    equals the prior by construction, so with ehr_prior_mult=1 the overall
    estimate is not informative; use the subgroup and MAE columns, and set
    ehr_prior_mult != 1 to test a misspecified prior.

    Output sections:
        1) Simulation parameters + timings + AUCs (oracle, NTC, PU methods)
        2) Prevalence estimates — full train and test
           NTC-tMI gives a threshold, not probabilities: p_est_pu_* is the mean
           of its rescaled scores (not a prevalence estimate); p_est_pu_cc_* is
           classify-and-count, the share classified positive (score > 0.5).
           KM2 is run twice: on the raw features (p_est_ntc_km2_*, as in the
           pilot) and on the one-dimensional NTC score (p_est_ntc_km2s_*).
        3) Prevalence estimates — subpopulation (x1>0 and x2>0)
        4) Confusion matrix on test at threshold = mean(s_train)
        5) Confusion matrix on test at threshold = estimated prevalence
        6) StableSeverityPUL (run_stable=True), columns ssp_*: the data then
           come from simdata_groups_holdout (random groups with different
           recording, average c; a holdout of n_holdout with c_holdout of true
           cases recorded). The method fits a grid of candidate prevalences
           (stable_grid: low and high multiples of the best group's recorded
           rate, number of candidates), keeps the 95% likelihood set, and
           filters every candidate on the holdout: among the stable_filter[0]
           most severe holdout people, recorded / predicted >= stable_filter[1].
           p_est_ssp is the geometric midpoint of the candidates that pass;
           p_est_ssp_anchor always exists (the candidate closest to the middle
           of the filter's band). p_obs_holdout is the holdout's recorded rate.
    """
    import time
    from sklearn.metrics import roc_auc_score, confusion_matrix

    if run_sarem:
        from PUBiasCalibration.helper_files.sarpu.pu_learning import pu_learn_sar_em

    # ── data ────────────────────────────────────────────────────────────────
    if run_stable:
        (X_all, s_all, y_all, py_all, n_lp, lp_all, G_all, is_h) = simdata_groups_holdout(
            n=n_train + n_test, n_holdout=n_holdout, true_p=true_p, c=c,
            c_holdout=c_holdout, params=params, regime=regime, b=b,
            n_groups=n_groups, group_spread=group_spread, random_state=random_state)
        X_ho, s_ho, y_ho = X_all[is_h], s_all[is_h], y_all[is_h]
        X_all, s_all, y_all = X_all[~is_h], s_all[~is_h], y_all[~is_h]
        py_all, lp_all, G_all = py_all[~is_h], lp_all[~is_h], G_all[~is_h]
    else:
        X_all, s_all, y_all, py_all, n_lp, lp_all = simdata(
            n=n_train + n_test, true_p=true_p, c=c,
            params=params, regime=regime, b=b, random_state=random_state
        )
    X_tr, X_te = X_all[:n_train], X_all[n_train:]
    s_tr, s_te = s_all[:n_train], s_all[n_train:]
    y_tr, y_te = y_all[:n_train], y_all[n_train:]
    lp_tr      = lp_all[:n_train]
    py_tr, py_te = py_all[:n_train], py_all[n_train:]

    if y_tr.sum() == 0 or s_tr.sum() == 0:
        raise ValueError("No positives or no labeled positives in training set — "
                         "try increasing n or true_p")

    # ── subpopulation mask ───────────────────────────────────────────────────
    sub_tr = (X_tr[:, 0] > 0) & (X_tr[:, 1] > 0)
    sub_te = (X_te[:, 0] > 0) & (X_te[:, 1] > 0)

    # ── KM2 estimate of c (raw features, as in the pilot) ────────────────────
    t0 = time.time()
    c_hat = estimate_c_km2(X_tr, s_tr)["c_hat"] if km2_raw else np.nan
    t_km2 = time.time() - t0

    # ── fit models ───────────────────────────────────────────────────────────
    # Oracle
    t0 = time.time()
    model_oracle = LogisticRegression(max_iter=1000)
    model_oracle.fit(X_tr, y_tr)
    t_oracle = time.time() - t0

    # NTC
    t0 = time.time()
    model_ntc = LogisticRegression(max_iter=1000)
    model_ntc.fit(X_tr, s_tr)
    p_ntc_tr = model_ntc.predict_proba(X_tr)[:, 1]
    p_ntc_te = model_ntc.predict_proba(X_te)[:, 1]
    t_ntc = time.time() - t0

    # KM2 on the one-dimensional NTC score (kernel estimates degrade in high
    # dimensions; the score is a sufficient summary under SCAR)
    t0 = time.time()
    z_tr = model_ntc.decision_function(X_tr)[:, None]
    c_hat_s = estimate_c_km2(z_tr, s_tr, max_n=km2_max_n,
                             max_n_comp=km2_max_comp)["c_hat"]
    t_km2s = time.time() - t0

    # PUthreshold (NTC-tMI)
    t0 = time.time()
    model_pu = PUthreshold()
    model_pu.fit(X_tr, s_tr)
    p_pu_tr = model_pu.predict_proba(X_tr)[:, 1]
    p_pu_te = model_pu.predict_proba(X_te)[:, 1]
    t_pu = time.time() - t0

    # PGlin
    t0 = time.time()
    model_pg = PUGerych()
    model_pg.fit(X_tr, s_tr)
    p_pg_tr = model_pg.predict_proba(X_tr)[:, 1]
    p_pg_te = model_pg.predict_proba(X_te)[:, 1]
    t_pg = time.time() - t0
    
    # Modified LR for SCAR
    t0 = time.time()
    model_mlr = ModifiedLogisticRegression(max_iter=mlr_max_iter, l2=1e-4)
    model_mlr.fit(X_tr, s_tr)
    p_mlr_tr = model_mlr.predict_proba(X_tr)[:, 1]
    p_mlr_te = model_mlr.predict_proba(X_te)[:, 1]
    t_mlr = time.time() - t0

    # SAR-EM (optional)
    if run_sarem:
        t0 = time.time()
        clf_se, _, _ = pu_learn_sar_em(
            X_tr, s_tr, propensity_attributes=list(range(n_lp))
        )
        p_se_tr = clf_se.predict_proba(X_tr)
        p_se_te = clf_se.predict_proba(X_te)
        t_se = time.time() - t0
    else:
        p_se_tr = p_se_te = None
        t_se = np.nan

    # EHR-PUL (optional) — a failure here leaves the other methods' results intact
    ehr_prior = true_p * ehr_prior_mult
    p_ehr_tr = p_ehr_te = None
    t_ehr = ehr_n_iter = ehr_c_hat = np.nan
    ehr_error = None
    if run_ehrpul:
        t0 = time.time()
        try:
            model_ehr = EHRPUL(prior_mean=ehr_prior).fit(X_tr, s_tr)
            p_ehr_tr = model_ehr.predict_proba(X_tr)[:, 1]
            p_ehr_te = model_ehr.predict_proba(X_te)[:, 1]
            ehr_n_iter = model_ehr.n_iter_
            ehr_c_hat = model_ehr.c_hat_
        except Exception as e:
            ehr_error = str(e)
        t_ehr = time.time() - t0

    # StableSeverityPUL (optional): groups + better-recorded holdout
    ssp = {}
    if run_stable:
        from ehr_pul_stable import StableSeverityPUL
        from holdout_validation import score_on_holdout
        t0 = time.time()
        try:
            G_tr = G_all[:n_train]
            rates = np.array([s_tr[G_tr == k].mean() for k in range(n_groups)])
            rmax = float(rates.max())
            if stable_grid_abs is not None:
                # fixed, evenly spaced candidates (lo, hi, n), not tied to the data
                lo_a, hi_a, n_c = stable_grid_abs
                grid = np.linspace(lo_a, hi_a, int(n_c))
                step = float(grid[1] - grid[0])
            else:
                # multiples of the best-recorded group's rate, log-spaced
                lo_m, hi_m, n_c = stable_grid
                grid = np.geomspace(lo_m * rmax, min(hi_m * rmax, 0.6), int(n_c))
                step = float(grid[1] / grid[0])
            m_ssp = StableSeverityPUL(pi_grid=grid, tol=1e-9, max_iter=stable_max_iter)
            m_ssp.fit(X_tr, s_tr, G_tr)
            share, floor = stable_filter
            sc = score_on_holdout(m_ssp, X_ho, s_ho, completeness_floor=None,
                                  top_share=share, top_floor=floor)
            ok = sc[sc["passes"]]
            target = (floor + 1) / 2
            anchor = float(sc.loc[(sc["top_observed_expected"] - target).abs().idxmin(), "pi"])
            ssp = {"ssp_grid_lo": grid[0], "ssp_grid_hi": grid[-1], "ssp_grid_step": step,
                   "ssp_grid_kind": "linear" if stable_grid_abs is not None else "log",
                   "ssp_train_lower": m_ssp.pi_lower_, "ssp_train_upper": m_ssp.pi_upper_,
                   "ssp_train_best": m_ssp.pi_best_, "ssp_open_upper": int(m_ssp.open_upper_),
                   "ssp_n_pass": len(ok), "p_est_ssp_anchor": anchor,
                   "ssp_max_em_iter": int(max(f["n_iter"] for f in m_ssp.fits_)),
                   "ssp_rate_best_group": rmax}
            if len(ok):
                p_lo, p_hi = float(ok["pi"].min()), float(ok["pi"].max())
                ssp.update(ssp_pass_min=p_lo, ssp_pass_max=p_hi,
                           p_est_ssp=float(np.sqrt(p_lo * p_hi)))
        except Exception as e:
            ssp["ssp_error"] = f"{type(e).__name__}: {e}"
        ssp["t_ssp"] = round(time.time() - t0, 2)
        ssp["p_obs_holdout"] = round(float(s_ho.mean()), 5)
        ssp["p_sim_holdout"] = round(float(y_ho.mean()), 5)
        ssp["c_holdout"] = c_holdout
        ssp["n_holdout"] = n_holdout

    # ── helper functions ─────────────────────────────────────────────────────
    def safe_auc(y, prob):
        try:
            if prob is None or len(np.unique(y)) < 2:
                return np.nan
            return np.round(roc_auc_score(y, prob), 4)
        except Exception:
            return np.nan

    def prev(prob, mask=None):
        if prob is None:
            return np.nan
        p = prob[mask] if mask is not None else prob
        return np.nan if len(p) == 0 else np.round(p.mean(), 5)

    def mae(prob, truth):
        """Mean absolute error of P(Y=1|x) against the true generative probability."""
        return np.nan if prob is None else np.round(np.mean(np.abs(prob - truth)), 5)

    def cm_stats(y, prob, threshold, prefix):
        out = {f"{prefix}_{k}": np.nan
               for k in ["TP", "TN", "FP", "FN", "TPR", "TNR", "PPV"]}
        if prob is None or threshold is None or np.isnan(threshold):
            return out
        try:
            yhat = (prob >= threshold).astype(int)
            if len(np.unique(y)) < 2:
                return out
            tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
            out.update({
                f"{prefix}_TP":  int(tp),
                f"{prefix}_TN":  int(tn),
                f"{prefix}_FP":  int(fp),
                f"{prefix}_FN":  int(fn),
                f"{prefix}_TPR": np.round(tp / (tp + fn), 4) if (tp + fn) > 0 else np.nan,
                f"{prefix}_TNR": np.round(tn / (tn + fp), 4) if (tn + fp) > 0 else np.nan,
                f"{prefix}_PPV": np.round(tp / (tp + fp), 4) if (tp + fp) > 0 else np.nan,
            })
        except Exception:
            pass
        return out

    # ── prevalence ───────────────────────────────────────────────────────────
    p_obs_tr      = np.round(s_tr.mean(), 5)
    p_est_ntc_km2_tr = np.round(p_obs_tr / c_hat, 5) if (not np.isnan(c_hat) and c_hat > 0) else np.nan
    p_est_ntc_km2_te = np.round(np.mean(p_ntc_te) / c_hat, 5) if (not np.isnan(c_hat) and c_hat > 0) else np.nan

    # NTC-tMI: cannot estimate prevalence well — tau sits near median of unlabelled
    # scores by design. 
    p_est_pu_tr = prev(p_pu_tr)
    p_est_pu_te = prev(p_pu_te)
    p_est_pu_cc_tr = np.round(np.mean(p_pu_tr > 0.5), 5)
    p_est_pu_cc_te = np.round(np.mean(p_pu_te > 0.5), 5)
    ok_s = not np.isnan(c_hat_s) and c_hat_s > 0
    p_est_ntc_km2s_tr = np.round(p_obs_tr / c_hat_s, 5) if ok_s else np.nan
    p_est_ntc_km2s_te = np.round(np.mean(p_ntc_te) / c_hat_s, 5) if ok_s else np.nan

    p_est_pg_tr = prev(p_pg_tr)
    p_est_pg_te = prev(p_pg_te)
    p_est_mlr_tr = prev(p_mlr_tr)
    p_est_mlr_te = prev(p_mlr_te)
    p_est_se_tr = prev(p_se_tr) if run_sarem else np.nan
    p_est_se_te = prev(p_se_te) if run_sarem else np.nan
    p_est_ehr_tr = prev(p_ehr_tr)
    p_est_ehr_te = prev(p_ehr_te)

    # ── assemble row ─────────────────────────────────────────────────────────
    row = {
        # 1) simulation parameters
        "n_train":        n_train,
        "n_test":         n_test,
        "n_s_train":    sum(s_tr),
        "n_y_train":    sum(y_tr),
        "n_s_test":     sum(s_te),
        "n_y_test":     sum(y_te),
        "true_p":         true_p,
        "c":              c,
        "params":         params,
        "regime":         regime,
        "b":              b,
        "n_label_params": n_lp,
        "random_state":   random_state,

        # 1) timings (seconds)
        "t_oracle": np.round(t_oracle, 4),
        "t_ntc":    np.round(t_ntc,    4),
        "t_pu":     np.round(t_pu,     4),
        "t_pg":     np.round(t_pg,     4),
        "t_mlr":    np.round(t_mlr,    4),
        "t_km2":    np.round(t_km2,    4),
        "t_km2s":   np.round(t_km2s,   4),
        "mlr_converged": int(bool(getattr(model_mlr, "converged_", False))),
        "c_hat_km2":  c_hat,
        "c_hat_km2s": c_hat_s,
        "t_se":     np.round(t_se,     4),
        "t_ehr":    np.round(t_ehr,    4),

        # 1) AUCs — train
        #"auc_oracle_y": safe_auc(y_tr, model_oracle.predict_proba(X_tr)[:, 1]),
        "auc_lp_y":     safe_auc(y_tr, lp_tr),
        #"auc_lp_s":     safe_auc(s_tr, lp_tr),
        "auc_ntc_s":    safe_auc(s_tr, p_ntc_tr),
        "auc_ntc_y":    safe_auc(y_tr, p_ntc_tr),
        #"auc_pu_y":     safe_auc(y_tr, p_pu_tr),
        #"auc_pg_y":     safe_auc(y_tr, p_pg_tr),
        #"auc_se_y":     safe_auc(y_tr, p_se_tr) if run_sarem else np.nan,

        # 2) prevalence — full train
        "p_sim_tr":         np.round(y_tr.mean(), 4),
        #"p_true_tr":       np.round(py_tr.mean(), 4),
        "p_obs_tr":         p_obs_tr,
        #"c_hat_km2":       np.round(c_hat, 4),
        "p_est_ntc_tr":     prev(p_ntc_tr),
        "p_est_ntc_km2_tr": p_est_ntc_km2_tr,
        "p_est_pu_tr":      p_est_pu_tr,    
        "p_est_pu_cc_tr":   p_est_pu_cc_tr,
        "p_est_ntc_km2s_tr": p_est_ntc_km2s_tr,
        "p_est_pg_tr":      p_est_pg_tr,
        "p_est_mlr_tr":     p_est_mlr_tr,
        "p_est_se_tr":      p_est_se_tr,
        "p_est_ehr_tr":     p_est_ehr_tr,

        # 2) prevalence — full test
        "p_sim_te":         np.round(y_te.mean(), 4),
        "p_obs_te":         np.round(s_te.mean(), 4),
        "p_est_ntc_te":     prev(p_ntc_te),
        "p_est_ntc_km2_te": p_est_ntc_km2_te,
        "p_est_pu_te":      p_est_pu_te,      
        "p_est_pu_cc_te":   p_est_pu_cc_te,
        "p_est_ntc_km2s_te": p_est_ntc_km2s_te,
        "p_est_pg_te":      p_est_pg_te,
        "p_est_mlr_te":     p_est_mlr_te,
        "p_est_se_te":      p_est_se_te,
        "p_est_ehr_te":     p_est_ehr_te,

        # 2b) calibration on test: MAE vs true P(Y=1|x)
        "mae_ntc_km2_te":   mae(np.clip(p_ntc_te / c_hat, 0, 1), py_te)
                            if (not np.isnan(c_hat) and c_hat > 0) else np.nan,
        "mae_pg_te":        mae(p_pg_te, py_te),
        "mae_mlr_te":       mae(p_mlr_te, py_te),
        "mae_se_te":        mae(p_se_te, py_te),
        "mae_ehr_te":       mae(p_ehr_te, py_te),

        # 2c) EHR-PUL settings and diagnostics
        "ehr_prior":        np.round(ehr_prior, 5),
        "ehr_prior_mult":   ehr_prior_mult,
        "ehr_n_iter":       ehr_n_iter,
        "ehr_c_hat":        np.round(ehr_c_hat, 4),
        "ehr_error":        ehr_error,

        # 3) subpopulation (x1>0, x2>0) — train
        #"n_sub_tr":        int(sub_tr.sum()),
        #"p_sim_sub_tr":    np.round(y_tr[sub_tr].mean(), 5) if sub_tr.sum() > 0 else np.nan,
        "p_obs_sub_tr":     np.round(s_tr[sub_tr].mean(), 5) if sub_tr.sum() > 0 else np.nan,
        "p_true_sub_tr":    np.round(py_tr[sub_tr].mean(), 5) if sub_tr.sum() > 0 else np.nan,
        "p_est_pu_sub_tr":  prev(p_pu_tr, sub_tr),
        "p_est_pg_sub_tr":  prev(p_pg_tr, sub_tr),
        "p_est_mlr_sub_tr": prev(p_mlr_tr, sub_tr),
        "p_est_se_sub_tr":  prev(p_se_tr, sub_tr) if run_sarem else np.nan,
        "p_est_ehr_sub_tr": prev(p_ehr_tr, sub_tr),

        # 3) subpopulation — test
        #"n_sub_te":        int(sub_te.sum()),
        "p_obs_sub_te":     np.round(s_te[sub_te].mean(), 5) if sub_te.sum() > 0 else np.nan,
        "p_true_sub_te":    np.round(py_te[sub_te].mean(), 5) if sub_te.sum() > 0 else np.nan,
        "p_est_pu_sub_te":  prev(p_pu_te, sub_te),
        "p_est_pg_sub_te":  prev(p_pg_te, sub_te),
        "p_est_mlr_sub_te": prev(p_mlr_te, sub_te),
        "p_est_se_sub_te":  prev(p_se_te, sub_te) if run_sarem else np.nan,
        "p_est_ehr_sub_te": prev(p_ehr_te, sub_te),
    }

    # 4) confusion matrix at threshold = observed prevalence (mean s_train)
    #thresh_obs = p_obs_tr
    #for pfx, prob in [("pu", p_pu_te), 
    #                  ("pg", p_pg_te),
    #                  ("se", p_se_te if run_sarem else None)]:
    #    row.update(cm_stats(y_te, prob, thresh_obs, f"cm_obs_{pfx}"))

    # 5) confusion matrix at threshold = model's estimated prevalence
    for pfx, prob, thresh in [
        ("ntc", p_ntc_te, np.mean(s_tr)), 
        ("pu", p_pu_te, p_est_pu_tr),    
        ("pg", p_pg_te, p_est_pg_tr),
        ("mlr", p_mlr_te, p_est_mlr_tr),
        ("se", p_se_te if run_sarem else None, p_est_se_tr),
        ("ehr", p_ehr_te, p_est_ehr_tr),
    ]:
        t = thresh if (thresh is not None and not np.isnan(thresh)) else np.nan
        row.update(cm_stats(y_te, prob, t, f"cm_est_{pfx}"))

    # 6) StableSeverityPUL — every column present, NaN when not reached
    if run_stable:
        keys = ["p_est_ssp", "ssp_pass_min", "ssp_pass_max", "p_est_ssp_anchor", "ssp_n_pass",
                "ssp_train_lower", "ssp_train_upper", "ssp_train_best", "ssp_open_upper",
                "ssp_grid_lo", "ssp_grid_hi", "ssp_grid_step", "ssp_rate_best_group",
                "ssp_max_em_iter", "t_ssp", "p_obs_holdout", "p_sim_holdout",
                "c_holdout", "n_holdout", "ssp_error"]
        row.update({k: ssp.get(k, np.nan) for k in keys})

    return row


# ═══════════════════════════════════════════════════════════════════════════
# Wrapper with error handling
# ═══════════════════════════════════════════════════════════════════════════
def _run_safe(kwargs):
    print(".", end="", flush=True)
    try:
        result = run_simulation(**kwargs)
        result["error"] = None
        return result
    except Exception as e:
        print(f"\n  [FAILED] {kwargs} — {e}", flush=True)
        return {"error": str(e), **kwargs}

# ═══════════════════════════════════════════════════════════════════════════
# Plot simulation results 
# ═══════════════════════════════════════════════════════════════════════════
def plot_simulation_results(df):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np

    prev_cols = {
        "p_sim_tr":          "True P(Y=1)",
        "p_obs_tr":          "Observed P(S=1)",
        "p_est_ntc_km2_tr":  "NTC + KM2",
        "p_est_pg_tr":       "PGlin",
        "p_est_mlr_tr":      "MLR",
        "p_est_se_tr":       "SAR-EM",
        # EHR-PUL is left out: its overall prevalence equals the prior by construction
    }

    colors = {
        "p_sim_tr":          "#1B263B",
        "p_obs_tr":          "#888780",
        "p_est_ntc_km2_tr":  "#BA7517",
        "p_est_pg_tr":       "#7F77DD",
        "p_est_mlr_tr":      "#D85A30",
        "p_est_se_tr":       "#1D9E75",
    }

    true_ps  = sorted(df["true_p"].unique())
    bs       = sorted(df["b"].unique())
    cs       = sorted(df["c"].unique())
    params_l = sorted(df["params"].unique())
    regimes  = ["scar", "sar", "sar2"]

    row_keys = [(tp, b, c, p)
            for tp in true_ps
            for b  in bs
            for c  in cs
            for p  in params_l]
    n_rows = len(row_keys)
    n_cols   = len(regimes)

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(5 * n_cols, 4 * n_rows),
                              sharey=False)
    axes = np.array(axes).reshape(n_rows, n_cols)

    rng = np.random.default_rng(42)

    for row_idx, (tp, b, c_val, p_val) in enumerate(row_keys):
        for col_idx, regime in enumerate(regimes):
            ax = axes[row_idx, col_idx]

            mask = ((df["true_p"] == tp)     &
                (df["b"]      == b)      &
                (df["c"]      == c_val)  &
                (df["params"] == p_val)  &
                (df["regime"] == regime))
            
            sub = df[mask]

            if len(sub) == 0:
                ax.set_visible(False)
                continue

            x_positions = list(range(len(prev_cols)))

            for xi, (col, label) in enumerate(prev_cols.items()):
                if col not in df.columns:
                    continue
                vals = sub[col].dropna().values
                if len(vals) == 0:
                    continue

                jitter = rng.uniform(-0.12, 0.12, len(vals))
                ax.scatter(xi + jitter, vals,
                           color=colors[col], alpha=0.7, s=40, zorder=3)
                ax.plot([xi - 0.25, xi + 0.25],
                        [vals.mean(), vals.mean()],
                        color=colors[col], lw=2.5, zorder=4)
                if len(vals) > 1:
                    sd = vals.std()
                    ax.fill_between([xi - 0.2, xi + 0.2],
                                    vals.mean() - sd, vals.mean() + sd,
                                    color=colors[col], alpha=0.12, zorder=2)

            ax.axhline(tp, color="#1B263B", lw=1.0, ls="--", alpha=0.6)

            ax.set_xticks(x_positions)
            ax.set_xticklabels(list(prev_cols.values()),
                               rotation=30, ha="right", fontsize=8)
            ax.set_title(
            f"{regime.upper()}  |  true_p={tp}  b={b}  c={c_val}  p={p_val}",
            fontsize=11, pad=4
            )

            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=11)

            if col_idx == 0:
                ax.set_ylabel("Prevalence estimate", fontsize=8)

    # legend
    patches = [mpatches.Patch(color=colors[col], label=label)
               for col, label in prev_cols.items()]
    fig.legend(handles=patches, loc="lower center", ncol=len(prev_cols),
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.02))

    def fmt(col):
        vals = df[col].unique()
        return str(int(vals[0])) if len(vals) == 1 else str(sorted(vals))

    fig.suptitle(
        f"Prevalence estimates by method, regime and signal strength\n"
        f"n_train={fmt('n_train')} params={fmt('params')}",
        fontsize=14, y=1.01
    )

    # plt.tight_layout()
    #plt.savefig(plotname, bbox_inches="tight")
    
    return plt


def build_grid1(sims=10):
    grid1 = [
        {"n_train":5000, "n_test": 5000,
        "true_p": tp, "c": c, "params": p, "regime": r, "b": b,
        "random_state": random_state,    
        "run_sarem": True}
        for tp   in [0.5]
        for c    in [0.25]
        for p    in [15]
        for r    in ["scar", "sar", "sar2"]
        for b    in [1, 1.5]
        for random_state in np.arange(100, 100+sims)
    ]
    return grid1

def build_grid2(sims = 10):
    grid2 = [
        {"n_train": 100000, "n_test": 100000,
        "true_p": tp, "c": c, "params": p, "regime": r, "b": b,
        "random_state": random_state,    
        "run_sarem": True}
        for tp   in [0.10]
        for c    in [0.5]
        for p    in [100]
        for r    in ["scar", "sar", "sar2"]
        for b    in [1.5]
        for random_state in np.arange(100, 100+sims)
    ]
    return grid2 

def build_grid3(sims=10):
    grid3 = [
        {"n_train": 100000, "n_test": 100000,
        "true_p": tp, "c": c, "params": p, "regime": r, "b": b,
        "random_state": random_state,    
        "run_sarem": True}
        for tp   in [0.03] 
        for c    in [0.5] #
        for p    in [100] 
        for r    in ["scar", "sar", "sar2"]
        for b    in [1, 1.5] # 1.5 - grid3, 1 - grid3b
        for random_state in np.arange(100, 100+sims)
    ]
    return grid3


# ═══════════════════════════════════════════════════════════════════════════
# MAIN 
# ═══════════════════════════════════════════════════════════════════════════

