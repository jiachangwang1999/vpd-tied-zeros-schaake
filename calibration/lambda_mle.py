# -*- coding: utf-8 -*-
"""
Regional maximum likelihood estimate of the power-transform exponent.

The calibration transforms rainfall with w = z**lambda before the bivariate
normal model is fitted. One lambda is estimated for the observations and one
for the forecasts, shared by all grid cells of the domain, from the profile
censored likelihood of Du et al. (2022, J. Hydrol., 610, 127912, Eq. 4).

Censoring thresholds: 0.2 mm/day for observations (gauge resolution),
0.01 mm/day for forecasts (floor of the model output).

Used by seasonal_calibration.fit_region_lambda().
"""
import numpy as np
from scipy.stats import norm
from scipy.special import ndtr

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

CENSOR_OBS = 0.2
CENSOR_FCST = 0.01

def _fit_lambda(y_2d, yc, lam0=0.25):
    T, S = y_2d.shape

    flat_above = []
    flat_log = []
    n_list = np.zeros(S, dtype=np.int64)
    n_below_list = np.zeros(S, dtype=np.int64)
    sum_list = np.zeros(S, dtype=np.float64)
    sum2_list = np.zeros(S, dtype=np.float64)
    valid = np.zeros(S, dtype=bool)

    for s in range(S):
        y = y_2d[:, s]
        y = y[~np.isnan(y)]
        if y.size == 0:
            continue
        above = y[y > yc]
        n_below = y.size - above.size
        if above.size < 2:
            continue
        flat_above.append(above)
        flat_log.append(np.log(above))
        n_list[s] = above.size
        n_below_list[s] = n_below
        sum_list[s] = above.sum()
        sum2_list[s] = (above ** 2).sum()
        valid[s] = True

    if not valid.any():
        return lam0, 0.0

    flat_above = np.concatenate(flat_above)   # (N_total,)
    flat_log = np.concatenate(flat_log)
    n_valid = valid.sum()
    n_arr = n_list[valid]                       # (n_valid,)
    n_below_arr = n_below_list[valid]
    sum_arr = sum_list[valid]
    sum2_arr = sum2_list[valid]
    bounds = np.concatenate([[0], np.cumsum(n_arr)])
    N_total = n_arr + n_below_arr

    def _em_batch(lam):
        zc = yc ** lam
        z = flat_above ** lam                  # (N_total,)
        z_sum = np.add.reduceat(z, bounds[:-1])
        z2_sum = np.add.reduceat(z ** 2, bounds[:-1])
        mu = z_sum / n_arr
        sig = np.sqrt(np.maximum(z2_sum / n_arr - mu ** 2, 1e-12))
        for _ in range(60):
            a = (zc - mu) / sig
            phi = norm.pdf(a)
            Phi = ndtr(a)
            lam_mills = np.where(Phi > 1e-300, phi / np.where(Phi > 1e-300, Phi, 1.0),
                                 -a)
            E_cen = mu - sig * lam_mills
            E2_cen = mu ** 2 + sig ** 2 - sig * (zc + mu) * lam_mills
            mu_new = (z_sum + n_below_arr * E_cen) / N_total
            E2_all = z2_sum + n_below_arr * E2_cen
            var_new = E2_all / N_total - mu_new ** 2
            var_new = np.where(var_new > 0, var_new, 1e-12)
            sig_new = np.sqrt(var_new)
            conv = (np.abs(mu_new - mu) < 1e-4) & (np.abs(sig_new - sig) < 1e-4)
            mu = np.where(np.isfinite(mu_new), mu_new, mu)
            sig = np.where(np.isfinite(sig_new), sig_new, sig)
            if conv.all():
                break
        return mu, sig, z

    def neg_ll(lam):
        lam = float(np.clip(np.asarray(lam, dtype=np.float64), 1e-4, 0.9999).item())
        zc = yc ** lam
        mu, sig, z = _em_batch(lam)
        zz = (z - np.repeat(mu, n_arr)) / np.repeat(sig, n_arr)
        ll_above_parts = -0.5 * (zz ** 2) - np.log(np.repeat(sig, n_arr))
        ll_above = np.add.reduceat(ll_above_parts, bounds[:-1]) \
                   - 0.5 * n_arr * np.log(2 * np.pi) \
                   + n_arr * np.log(lam) \
                   + (lam - 1) * np.add.reduceat(flat_log, bounds[:-1])
        p = ndtr((zc - mu) / sig)
        p = np.clip(p, 1e-300, 1.0)
        ll_below = n_below_arr * np.log(p)
        return -float((ll_above + ll_below).sum())

    from scipy.optimize import minimize_scalar
    res = minimize_scalar(neg_ll, bounds=(1e-3, 0.9999), method='bounded',
                          options={'xatol': 1e-4})
    lam = float(np.clip(res.x, 1e-4, 0.9999))
    return lam, -res.fun

def fit_region_lambda(awap_region, ecmwf_region):
    lam_obs, _ = _fit_lambda(awap_region, CENSOR_OBS)
    lam_fcst, _ = _fit_lambda(ecmwf_region, CENSOR_FCST)
    return lam_obs, lam_fcst
