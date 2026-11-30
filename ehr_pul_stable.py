# -*- coding: utf-8 -*-
"""
ehr_pul_stable.py
=================
EHR-PUL without a prevalence input. The true prevalence pi is a parameter
that is estimated from two structural assumptions only:

1. Latent severity. Each person has a severity z = x'beta. The probability
   that a true case is recorded rises with severity:
       e(x, g) = sigmoid(a_g + h(z)),   h monotone increasing.

2. Stable subgroups. A chosen categorical feature G shifts recording (a_g)
   but not the true rate: the marginal prevalence is the same in every
   group,
       mean_{i in g} f(x_i, g) = pi   for all g,
   with f(x, g) = sigmoid(alpha_g + x'beta).

What the data can and cannot say
--------------------------------
Recording probabilities cannot exceed 1, so pi cannot be below what the
best-recorded group requires: the data give a sharp lower end. Above it the
fit is usually almost flat. The class therefore reports the *set* of pi
values the data do not reject (a profile-likelihood set), not one number:

    pi_lower_   smallest pi in the set
    pi_upper_   largest pi in the set
    open_upper_ True when the set reaches the top of the grid, i.e. the data
                put no upper limit on pi

Each pi in the set has its own fitted model. `implied_prevalence` and
`screen` tabulate what each fit implies for overall and subgroup prevalence
so the fits can be checked against outside knowledge after fitting.

Usage
-----
    m = StableSeverityPUL().fit(X, s, groups)      # groups=None: severity assumption only
    m.profile_                        # one row per candidate pi
    m.pi_lower_, m.pi_upper_, m.open_upper_
    tab = m.implied_prevalence({"male": male_mask, "female": ~male_mask})
    m.screen(tab, {"overall": (0.01, 0.05), ("male", "female"): (1.0, 2.0)})
    p = m.predict_proba(X_new, groups_new, pi=m.pi_lower_)[:, 1]
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from ehr_pul import _calibrate_intercept, _e_step

_LR_CUT_95 = 1.92          # half the 95% chi-square(1) quantile, in log-likelihood units
_E_FLOOR, _E_CEIL = 1e-6, 1 - 1e-6


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-np.clip(v, -35, 35)))


def _solve_shift(h, w, target, lo=-25.0, hi=25.0):
    """Shift a with sum(w * sigmoid(a + h)) == target (monotone in a)."""
    if target >= w.sum() * (1 - 1e-9):
        return hi
    for _ in range(80):
        mid = (lo + hi) / 2
        if (w * _sigmoid(mid + h)).sum() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class StableSeverityPUL:
    """
    Parameters
    ----------
    pi_grid : array-like or None
        Candidate prevalences. Default: 14 values, log-spaced from 0.8x to 6x
        the highest group recorded rate (capped at 0.5).
    min_group_size : int
        Groups smaller than this are ignored when locating the highest
        recorded rate for the default grid.
    n_knots, spline_C : spline for h(z) and its inverse L2 strength.
    f_C : inverse L2 strength of the outcome logistic regression.
    max_iter, tol : EM iterations per candidate pi and stopping tolerance on
        the mean log-likelihood.
    verbose : print one line per candidate pi.
    """

    def __init__(self, pi_grid=None, min_group_size=500, n_knots=5, spline_C=1.0,
                 f_C=1.0, max_iter=40, tol=1e-7, verbose=False):
        self.pi_grid = pi_grid
        self.min_group_size = min_group_size
        self.n_knots = n_knots
        self.spline_C = spline_C
        self.f_C = f_C
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose

    # ── pieces of one constrained fit ──────────────────────────────────────
    def _alphas(self, z, gidx, pi):
        """Group intercepts so that mean f in every group equals pi."""
        return np.array([_calibrate_intercept(z[gidx == k], pi) for k in range(self.K_)])

    def _fit_beta(self, ey, lr):
        """
        Weighted logistic regression on soft labels: every row counts as a
        case with weight P(Y=1|x,S); unlabelled rows also count as a non-case
        with the remaining weight. `lr` is warm-started across EM iterations.
        """
        w2 = np.concatenate([ey, 1.0 - ey[self._unl]])
        lr.fit(self._XD2, self._y2, sample_weight=w2)
        return lr.coef_[0][: self._p]

    def _fit_recording(self, z, gidx, D, s, ey, lr):
        """
        logit e = a_g + h(z): spline logistic regression of S on severity and
        group, weighted by P(Y=1|x,S); h projected onto an increasing curve;
        a_g re-solved so each group's weighted recorded count is matched.
        """
        zs = (z - self.z_mu_) / self.z_sd_
        keep = ey > 1e-8
        spl = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                extrapolation="linear", include_bias=False)
        B = spl.fit_transform(zs.reshape(-1, 1))
        lr.fit(np.hstack([B, D])[keep], s[keep], sample_weight=ey[keep])
        h_raw = B @ lr.coef_[0][: B.shape[1]]

        iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
        iso.fit(zs, h_raw, sample_weight=np.maximum(ey, 1e-8))
        h = iso.predict(zs)

        a = np.zeros(self.K_)
        for k in range(self.K_):
            m = gidx == k
            a[k] = _solve_shift(h[m], ey[m], (ey[m] * s[m]).sum())
        e = np.clip(_sigmoid(a[gidx] + h), _E_FLOOR, _E_CEIL)
        return e, {"iso": iso, "a": a}

    def _fit_at(self, X, D, gidx, s, pi):
        beta = self.beta0_.copy()
        z = X @ beta
        alpha = self._alphas(z, gidx, pi)
        f = _sigmoid(alpha[gidx] + z)
        e = np.clip(self.rate_g_[gidx] / pi, 0.01, 0.99)
        lr_f = LogisticRegression(C=self.f_C, max_iter=1000, fit_intercept=False, warm_start=True)
        lr_e = LogisticRegression(C=self.spline_C, max_iter=1000, fit_intercept=False,
                                  warm_start=True)

        prev_ll, ll, rec = -np.inf, -np.inf, None
        for it in range(self.max_iter):
            ey = _e_step(f, e, s)
            beta = self._fit_beta(ey, lr_f)
            z = X @ beta
            alpha = self._alphas(z, gidx, pi)
            f = _sigmoid(alpha[gidx] + z)
            e, rec = self._fit_recording(z, gidx, D, s, ey, lr_e)
            g = np.clip(f * e, 1e-12, 1 - 1e-12)
            ll = np.mean(s * np.log(g) + (1 - s) * np.log(1 - g))
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        w = f / f.sum()
        compl_g = np.array([(f[gidx == k] * e[gidx == k]).sum() / f[gidx == k].sum()
                            for k in range(self.K_)])
        return {"pi": pi, "beta": beta, "alpha": alpha, "a": rec["a"], "iso": rec["iso"],
                "f": f, "e": e, "loglik": ll * len(s), "n_iter": it + 1,
                "completeness": float((w * e).sum()), "completeness_g": compl_g}

    # ── fit: profile over pi ───────────────────────────────────────────────
    def fit(self, X, s, groups=None):
        """groups=None fits the severity assumption alone (one population)."""
        X = np.asarray(X, dtype=float)
        s = np.asarray(s).astype(int)
        if groups is None:
            groups = np.zeros(len(s), dtype=int)
        self.levels_, gidx = np.unique(np.asarray(groups), return_inverse=True)
        self.K_ = len(self.levels_)
        if s.sum() == 0:
            raise ValueError("No labelled positives.")
        D = np.eye(self.K_)[gidx]

        self.n_g_ = np.bincount(gidx, minlength=self.K_)
        self.rate_g_ = np.bincount(gidx, weights=s, minlength=self.K_) / self.n_g_
        big = self.n_g_ >= self.min_group_size
        self.max_rate_ = float(self.rate_g_[big].max() if big.any() else self.rate_g_.max())

        grid = self.pi_grid
        if grid is None:
            grid = np.geomspace(0.8 * self.max_rate_, min(6 * self.max_rate_, 0.5), 14)
        grid = np.sort(np.asarray(grid, dtype=float))

        # shared starting point: naive classifier (labelled vs unlabelled)
        self.beta0_ = LogisticRegression(C=self.f_C, max_iter=1000).fit(X, s).coef_[0]
        z0 = X @ self.beta0_
        self.z_mu_, self.z_sd_ = float(z0.mean()), float(z0.std() + 1e-12)

        # design for the soft-label regression, built once and reused by every candidate
        XD = np.hstack([X, D])
        self._p = X.shape[1]
        self._unl = s == 0
        self._XD2 = np.vstack([XD, XD[self._unl]])
        self._y2 = np.concatenate([np.ones(len(s)), np.zeros(int(self._unl.sum()))])
        self.fits_ = []
        for pi in grid:
            fit = self._fit_at(X, D, gidx, s, float(pi))
            self.fits_.append(fit)
            if self.verbose:
                print(f"  pi={pi:.4f}  loglik={fit['loglik']:.2f}  "
                      f"completeness={fit['completeness']:.3f}  iters={fit['n_iter']}")

        del self._XD2, self._y2
        ll = np.array([f["loglik"] for f in self.fits_])
        drop = ll.max() - ll
        in_set = drop <= _LR_CUT_95
        self.profile_ = pd.DataFrame({
            "pi": grid,
            "loglik": ll,
            "loglik_drop": drop,
            "in_95_set": in_set,
            "completeness": [f["completeness"] for f in self.fits_],
            "max_group_completeness": [f["completeness_g"].max() for f in self.fits_],
        })
        self.pi_best_ = float(grid[ll.argmax()])
        self.pi_lower_ = float(grid[in_set].min())
        self.pi_upper_ = float(grid[in_set].max())
        self.open_upper_ = bool(in_set[-1])
        self.open_lower_ = bool(in_set[0])
        return self

    # ── using the fits ─────────────────────────────────────────────────────
    def _get(self, pi):
        pis = np.array([f["pi"] for f in self.fits_])
        return self.fits_[int(np.abs(pis - (self.pi_best_ if pi is None else pi)).argmin())]

    def predict_proba(self, X, groups=None, pi=None):
        """
        [P(Y=0|x), P(Y=1|x)] from the fit at the grid value closest to `pi`.
        groups may be omitted only when the model was fitted without groups.
        """
        fit = self._get(pi)
        if groups is None:
            if self.K_ > 1:
                raise ValueError("This model was fitted with groups; pass groups.")
            gidx = np.zeros(len(X), dtype=int)
        else:
            gidx = np.searchsorted(self.levels_, np.asarray(groups))
        f = _sigmoid(fit["alpha"][gidx] + np.asarray(X, dtype=float) @ fit["beta"])
        return np.column_stack([1 - f, f])

    def implied_prevalence(self, subgroups=None, only_in_set=False):
        """
        Table with one row per candidate pi: the prevalence each fit implies
        overall and in each named subgroup (boolean masks over the training
        rows), plus the overall recording completeness.
        """
        subgroups = subgroups or {}
        rows = []
        for fit, keep in zip(self.fits_, self.profile_["in_95_set"]):
            if only_in_set and not keep:
                continue
            row = {"pi": fit["pi"], "in_95_set": bool(keep), "overall": fit["f"].mean(),
                   "completeness": fit["completeness"]}
            for name, mask in subgroups.items():
                row[name] = fit["f"][np.asarray(mask, dtype=bool)].mean()
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def screen(table, rules):
        """
        Mark each fit as plausible or not.

        rules: {"overall": (lo, hi)}            range for a prevalence column
               {("male", "female"): (lo, hi)}   range for the ratio of two columns
        Adds one boolean column per rule and `plausible` (all rules pass).
        """
        out = table.copy()
        flags = []
        for key, (lo, hi) in rules.items():
            if isinstance(key, tuple):
                name = f"ratio_{key[0]}_{key[1]}"
                out[name] = out[key[0]] / out[key[1]]
                val = out[name]
            else:
                name, val = key, out[key]
            out[f"ok_{name}"] = (val >= lo) & (val <= hi)
            flags.append(f"ok_{name}")
        out["plausible"] = out[flags].all(axis=1) if flags else True
        return out
