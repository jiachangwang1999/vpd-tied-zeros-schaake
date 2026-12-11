# -*- coding: utf-8 -*-
"""
The calibrated members, the template pool and the land grid, loaded once at
import. Every script that needs more than one of them imports this module
rather than reading the files again.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import numpy as np
import netCDF4 as nc4
from scipy.ndimage import uniform_filter
from scipy.special import ndtr, ndtri
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seasonal_calibration as F

OUT = config.CALIB_DIR
OBS_NC = config.OBS_FILE
POOL = config.POOL_DIR
NDAY, NMEM = 731, 50
SEED = 1234
R = 15

z = np.load(os.path.join(OUT, 'params.npz'))
par = np.asarray(z['par'], np.float64)
muo = np.asarray(z['muo'], np.float64)
sdo = np.asarray(z['sdo'], np.float64)
a_, b_, c_, d_, r_ = par[:, 0], par[:, 1], par[:, 2], par[:, 3], par[:, 4]
MF = a_[None, :] + b_[None, :] * muo
SF = np.maximum(c_[None, :] + d_[None, :] * sdo, 1e-6)
RHO = np.clip(r_, 0.0, 0.9999)
LAM_O, LAM_F = float(z['lam_o']), float(z['lam_f'])

obs = np.load(os.path.join(OUT, 'obs_te.npy'), mmap_mode='r')
fc = np.load(os.path.join(OUT, 'fc_te.npy'), mmap_mode='r')
mon = F.month_of_days(F.TE0, NDAY)

_P = {}
_V = {}
def pool(k):
    if k not in _P:
        _P[k] = np.load(os.path.join(POOL, 'pool_%02d.npy' % k), mmap_mode='r')
        _V[k] = np.load(os.path.join(POOL, 'vpdp_%02d.npy' % k), mmap_mode='r')
    return _P[k], _V[k]

d = nc4.Dataset(OBS_NC)
la = np.asarray(d.variables['lat_land'][:], np.float64)
lo = np.asarray(d.variables['lon_land'][:], np.float64)
d.close()
N = la.size
ai = np.rint((la + 90.0) / 0.05).astype(np.int64)
aj = np.rint((lo + 180.0) / 0.05).astype(np.int64)
key = {(int(ai[i]), int(aj[i])): i for i in range(N)}
I0, J0 = int(ai.min()), int(aj.min())
H, W = int(ai.max()) - I0 + 1, int(aj.max()) - J0 + 1

def gen(t):
    wc_f = float(F.Z_FC) ** LAM_F
    rng = np.random.default_rng(SEED + t)
    k = int(mon[t]); kk = k - 1
    o = np.asarray(obs[t], np.float64)
    f = F.pw_fwd(np.asarray(fc[t], np.float64), LAM_F)
    mf = MF[kk]; sf = SF[kk]; rr = RHO
    mo_t = muo[kk]; so_t = sdo[kk]
    np.minimum(f, mf + sf * ndtri(F.PEXT), out=f)
    low = f <= wc_f
    if low.any():
        u = rng.random(int(low.sum())) * np.maximum(ndtr((wc_f - mf[low]) / sf[low]), 1e-12)
        f[low] = mf[low] + sf[low] * ndtri(np.maximum(u, 1e-12))
    mu_c = mo_t + rr * (so_t / sf) * (f - mf)
    sd_c = so_t * np.sqrt(np.maximum(1.0 - rr ** 2, 0.0))
    y = F.pw_inv(mu_c[None, :] + sd_c[None, :]
                 * rng.normal(size=(NMEM, N)), LAM_O)
    np.maximum(y, 0.0, out=y)
    ys = np.sort(y, axis=0)

    Pn, Vn = pool(k)
    rng2 = np.random.default_rng(SEED + t + 777)
    oi = rng2.choice(Pn.shape[0], size=NMEM, replace=False)
    Tt = np.asarray(Pn[oi], np.float64)
    Vp = np.asarray(Vn[oi], np.float64)
    rnd = rng2.random((NMEM, N))

    order_n = np.argsort(Tt + rnd * 1e-6, axis=0, kind='stable')
    is0 = (Tt == 0.0)
    sec = np.where(is0, -Vp, 0.0) + rnd * 1e-9
    order_v = np.lexsort((sec, Tt), axis=0)

    ysh_n = np.empty_like(y); np.put_along_axis(ysh_n, order_n, ys, axis=0)
    ysh_v = np.empty_like(y); np.put_along_axis(ysh_v, order_v, ys, axis=0)

    k0 = is0.sum(0); m0 = (ys == 0.0).sum(0)
    return o, y, ys, ysh_n, ysh_v, float(np.maximum(0, k0 - m0).mean())

def grid_of(arr, a0, b0):
    n = 2 * R + 1
    G = np.full((n, n), np.nan)
    for rr_ in range(n):
        a = a0 + (n - 1 - rr_)
        for cc in range(n):
            j = key.get((a, b0 + cc))
            if j is not None:
                G[rr_, cc] = arr[j]
    return G

def iso_wet(M, thr=0.2):
    n = M.shape[0]
    wet = np.isfinite(M) & (M >= thr)
    land = np.isfinite(M)
    wet_nb = np.zeros_like(M, dtype=np.int16)
    land_nb = np.zeros_like(M, dtype=np.int16)
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            if da == 0 and db == 0:
                continue
            A = np.zeros_like(wet); B = np.zeros_like(land)
            ia = slice(max(0, da), n + min(0, da)); ib = slice(max(0, -da), n + min(0, -da))
            ja = slice(max(0, db), n + min(0, db)); jb = slice(max(0, -db), n + min(0, -db))
            A[ia, ja] = wet[ib, jb]
            B[ia, ja] = land[ib, jb]
            wet_nb += A.astype(np.int16)
            land_nb += B.astype(np.int16)
    return int((wet & (wet_nb == 0) & (land_nb >= 4)).sum())

def pick_center(o, tpl=None):
    sz = 2 * R + 1
    G = np.zeros((H, W)); V = np.zeros((H, W))
    G[ai - I0, aj - J0] = (o >= 0.2).astype(np.float64)
    V[ai - I0, aj - J0] = 1.0
    w = uniform_filter(G, size=sz, mode='constant')
    v = uniform_filter(V, size=sz, mode='constant')
    f = np.where(v > 0.80, w / np.maximum(v, 1e-6), -1.0)
    cost = np.abs(f - 0.45)
    cost[V < 1.0] = 9.0
    cost[:R, :] = 9.0; cost[-R:, :] = 9.0
    cost[:, :R] = 9.0; cost[:, -R:] = 9.0
    best = None
    for idx in np.argsort(cost.ravel())[:120]:
        ii, jj = np.unravel_index(idx, cost.shape)
        if cost[ii, jj] >= 9.0:
            break
        a0, b0 = int(ii + I0), int(jj + J0)
        sub = grid_of(o, a0, b0)
        pos = sub[np.isfinite(sub) & (sub > 0)]
        if pos.size < 200:
            continue
        if not (5.0 <= float(np.percentile(pos, 95)) <= 60.0):
            continue
        if tpl is None:
            return a0, b0
        iso = iso_wet(grid_of(tpl, a0, b0))
        if best is None or iso > best[2]:
            best = (a0, b0, iso)
    if best is not None:
        return best[0], best[1]
    ii, jj = np.unravel_index(np.argmin(cost), cost.shape)
    return int(ii + I0), int(jj + J0)
