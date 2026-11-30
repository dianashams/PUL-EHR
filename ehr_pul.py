# -*- coding: utf-8 -*-
"""
ehr_pul.py
==========
EHR-PUL: positive-unlabeled learning with a monotone propensity and a
prevalence prior.

Assumptions
-----------
1. Monotone propensity (Function of Posterior, Teisseyre et al. 2025):
       e(x) = P(S=1 | Y=1, x) = g(f(x)),   g monotone increasing,
   i.e. people with a stronger clinical signal are more likely to have the
   diagnosis recorded. g is estimated nonparametrically: a B-spline logistic
   regression of S on logit f(x), projected onto a monotone curve.

2. Prevalence prior:
       E[f(x)] = prior_mean,
   from external evidence (surveys, registers). Enforced by recalibrating the
   outcome-model intercept after every M-step; the coefficients stay free.

Estimation (EM)
---------------
    E-step : P(Y=1 | x, S=0) = f(1-e) / (1 - f e);  labelled cases get 1.
    M-step : refit f by logistic regression on the soft labels (duplicate
             trick), recalibrate its intercept to prior_mean;
             refit g by weighted spline logistic regression of S on logit f,
             with the soft labels as weights (e is only defined for Y=1),
             then project onto an increasing curve (isotonic regression).

Note for simulations: mean(f) equals prior_mean by construction, so the
overall prevalence estimate is not informative. Judge the model on subgroup
prevalence, calibration against the true P(Y=1|x), ranking, and sensitivity
to a misspecified prior.

Usage
-----
    model = EHRPUL(prior_mean=0.03)
    model.fit(X_train, s_train)
    p_y = model.predict_proba(X_test)[:, 1]
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

_EPS = 1e-6
_E_MIN, _E_MAX = 0.01, 0.99


def _logit(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _calibrate_intercept(eta_no_intercept, target_p, tol=1e-7, max_iter=200):
    """Return the intercept a such that mean(sigmoid(a + eta)) == target_p."""
    lo, hi = -30.0, 30.0
    mid = 0.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        mean_p = (1 / (1 + np.exp(-(mid + eta_no_intercept)))).mean()
        if abs(mean_p - target_p) < tol:
            break
        lo, hi = (mid, hi) if mean_p < target_p else (lo, mid)
    return mid


def _e_step(f_hat, e_hat, s):
    """Soft labels: P(Y=1 | x, S). Labelled cases are positive by the PU property."""
    denom = np.clip(1.0 - f_hat * e_hat, 1e-10, 1.0)
    p_hidden = f_hat * (1.0 - e_hat) / denom
    return np.clip(np.where(s == 1, 1.0, p_hidden), 0.0, 1.0)


class EHRPUL(BaseEstimator, ClassifierMixin):
    """
    Parameters
    ----------
    prior_mean : float
        Prior population prevalence; mean(f) is fixed to this value.
    prior_lo, prior_hi : float or None
        Plausible range for the prevalence. Only used to report
        `prior_in_range_` (whether prior_mean sits inside it); they do not
        change the fit.
    n_knots : int
        Knots of the B-spline for g. Keep small: g is anchored by the
        labelled cases only.
    spline_C : float
        Inverse L2 strength for the spline logistic regression.
    f_C : float
        Inverse L2 strength for the outcome logistic regression.
    max_iter : int
        Maximum EM iterations.
    tol : float
        Stop when the observed-data mean log-likelihood changes by < tol.
    verbose : bool
        Print one line per EM iteration.
    """

    def __init__(self, prior_mean=0.03, prior_lo=None, prior_hi=None,
                 n_knots=5, spline_C=1.0, f_C=1.0,
                 max_iter=30, tol=1e-6, verbose=False):
        self.prior_mean = prior_mean
        self.prior_lo = prior_lo
        self.prior_hi = prior_hi
        self.n_knots = n_knots
        self.spline_C = spline_C
        self.f_C = f_C
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose

    # ── outcome model f ────────────────────────────────────────────────────
    def _fit_f(self, X, ey):
        n = len(ey)
        X2 = np.vstack([X, X])
        y2 = np.concatenate([np.ones(n), np.zeros(n)])
        w2 = np.concatenate([ey, 1.0 - ey])
        keep = w2 > 0
        model = LogisticRegression(C=self.f_C, max_iter=1000)
        model.fit(X2[keep], y2[keep], sample_weight=w2[keep])
        return self._anchor(model, X)

    def _anchor(self, model, X):
        """Shift the intercept so mean(f) on the training data equals prior_mean."""
        eta = X @ model.coef_[0]
        model.intercept_[0] = _calibrate_intercept(eta, self.prior_mean)
        return model

    # ── propensity g(f) ────────────────────────────────────────────────────
    def _fit_g(self, f_hat, s, ey):
        """
        Weighted spline LR of S on logit f, weights = P(Y=1|x,S).
        Returns (spline pipeline, isotonic map on logit f, e_hat on training data).
        """
        z = _logit(f_hat).reshape(-1, 1)
        w = np.clip(ey, 0.0, 1.0)
        keep = w > 1e-8
        spline = Pipeline([
            ("spline", SplineTransformer(n_knots=self.n_knots, degree=3,
                                         knots="quantile", extrapolation="linear")),
            ("lr", LogisticRegression(C=self.spline_C, max_iter=1000)),
        ])
        spline.fit(z[keep], s[keep], lr__sample_weight=w[keep])
        e_raw = spline.predict_proba(z)[:, 1]

        # monotone projection in the order of f (not the order of the rows)
        iso = IsotonicRegression(increasing=True, y_min=_E_MIN, y_max=_E_MAX,
                                 out_of_bounds="clip")
        iso.fit(z.ravel(), e_raw, sample_weight=np.maximum(w, 1e-8))
        e_hat = np.clip(iso.predict(z.ravel()), _E_MIN, _E_MAX)
        return spline, iso, e_hat

    # ── fit ────────────────────────────────────────────────────────────────
    def fit(self, X, s):
        X = np.asarray(X, dtype=float)
        s = np.asarray(s).astype(int)
        if s.sum() == 0:
            raise ValueError("No labelled positives in the training data.")
        if not 0 < self.prior_mean < 1:
            raise ValueError("prior_mean must be in (0, 1).")
        if s.mean() > self.prior_mean:
            raise ValueError(
                f"Observed labelled rate {s.mean():.4f} exceeds prior_mean "
                f"{self.prior_mean:.4f}; the prior is incompatible with the data."
            )

        # initialise: NTC anchored to the prior; constant propensity
        f_model = LogisticRegression(C=self.f_C, max_iter=1000).fit(X, s)
        f_model = self._anchor(f_model, X)
        f_hat = f_model.predict_proba(X)[:, 1]
        e_hat = np.full(len(s), np.clip(s.mean() / self.prior_mean, _E_MIN, _E_MAX))

        prev_ll = -np.inf
        self.ll_history_ = []
        spline = iso = None
        delta = np.inf
        for it in range(self.max_iter):
            ey = _e_step(f_hat, e_hat, s)                 # E-step
            f_model = self._fit_f(X, ey)                  # M-step: f
            f_hat = f_model.predict_proba(X)[:, 1]
            spline, iso, e_hat = self._fit_g(f_hat, s, ey)  # M-step: g

            g_hat = np.clip(f_hat * e_hat, 1e-12, 1 - 1e-12)
            ll = np.mean(s * np.log(g_hat) + (1 - s) * np.log(1 - g_hat))
            self.ll_history_.append(ll)
            delta = abs(ll - prev_ll)
            if self.verbose:
                print(f"  iter {it + 1:3d}  ll={ll:.6f}  mean e={e_hat[s == 1].mean():.3f}"
                      f"  delta={delta:.2e}")
            if delta < self.tol:
                break
            prev_ll = ll

        self.f_model_ = f_model
        self.spline_ = spline
        self.iso_ = iso
        self.f_hat_train_ = f_hat
        self.e_hat_train_ = e_hat
        self.n_iter_ = it + 1
        self.converged_ = bool(delta < self.tol)
        self.classes_ = np.array([0, 1])
        lo = self.prior_lo if self.prior_lo is not None else 0.0
        hi = self.prior_hi if self.prior_hi is not None else 1.0
        self.prior_in_range_ = bool(lo <= self.prior_mean <= hi)
        return self

    # ── prediction ─────────────────────────────────────────────────────────
    def predict_proba(self, X):
        """Columns [P(Y=0|x), P(Y=1|x)]."""
        return self.f_model_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def predict_propensity(self, X):
        """Estimated e(x) = g(f(x)) = P(S=1 | Y=1, x)."""
        z = _logit(self.predict_proba(X)[:, 1])
        return np.clip(self.iso_.predict(z), _E_MIN, _E_MAX)

    @property
    def c_hat_(self):
        """Mean propensity among true positives, E[e(x) | Y=1], on the training data."""
        f, e = self.f_hat_train_, self.e_hat_train_
        return float((f * e).sum() / f.sum())
