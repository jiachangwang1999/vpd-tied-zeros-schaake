# -*- coding: utf-8 -*-
"""
Scoring functions for calibrated ensembles (no project dependencies).

    fair CRPS     Ferro (2014), unbiased form e1 - e2/2
    RD, VS        Zhao et al. (2023), Eqs. 5-8
    SAL           Wernli et al. (2008)
    alpha index   pseudo-PIT, Du et al. (2022), Eqs. 7-8

Conventions: an ensemble is an (M, N) array of members by cells, an
observation is an (N,) array. Every score is computed for one day and then
averaged over days, rather than pooled over the whole period.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

EPS = 1e-12

THR_DIV = 15.0
THR_FLOOR = 0.2
STRUCT8 = np.ones((3, 3), dtype=bool)

STRATA_PCT = [50.0, 75.0, 90.0, 99.0]
STRATA_NAME = ['dry (0-50)', 'light (50-75)', 'moderate (75-90)', 'heavy (90-99)', 'extreme (99-100)']

# =====================================================================
# =====================================================================
def point_metrics(y, o, pi=None, pj=None):
    y = np.asarray(y, np.float64)
    o = np.asarray(o, np.float64)
    M = y.shape[0]
    wj = (2.0 * np.arange(1, M + 1) - M - 1).astype(np.float64)
    den_w = float(M * (M - 1))

    e1 = np.abs(y - o[None, :]).mean(0)
    ys = np.sort(y, axis=0)
    e2 = 2.0 * (wj @ ys) / den_w
    rm = y.mean(0)

    v1 = (float(((y[:, pi] - y[:, pj]) ** 2).mean())
          if (pi is not None and np.size(pi)) else float('nan'))
    return dict(e1=float(e1.mean()), e2=float(e2.mean()),
                fair=float(e1.mean() - 0.5 * e2.mean()),
                mae=float(np.abs(rm - o).mean()),
                tot_n=float(rm.sum()), tot_d=float(o.sum()),
                a10_n=float(np.count_nonzero(rm > 10.0)),
                a10_d=float(np.count_nonzero(o > 10.0)),
                mr=float(rm.max()), mr_o=float(o.max()),
                var1=v1)

def pool_metrics(rows, var1_obs=None):
    def g(k):
        return np.asarray([r[k] for r in rows], np.float64)

    n = float(len(rows))
    e1 = g('e1').mean(); e2 = g('e2').mean()
    return dict(fair=float(e1 - 0.5 * e2), e1=float(e1), e2=float(e2),
                mae=float(g('mae').mean()),
                tot=float(g('tot_n').sum() / max(g('tot_d').sum(), EPS)),
                a10=float(g('a10_n').sum() / max(g('a10_d').sum(), EPS)),
                maxR=float(g('mr').mean() / max(g('mr_o').mean(), EPS)),
                var1=float(np.nanmean(g('var1'))),
                var1_obs=var1_obs)

# =====================================================================
# =====================================================================
def build_tri(ai, aj, n_land, ncells=20000, min_nb=4, seed=77,
              shape=(3601, 7201)):
    rs = np.random.default_rng(seed)
    gidx = np.full(shape, -1, np.int32)
    gidx[ai, aj] = np.arange(n_land, dtype=np.int32)
    S_sel = np.sort(rs.choice(n_land, min(ncells, n_land), replace=False))

    offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    c_list, n_list = [], []
    for di, dj in offs:
        gi = ai[S_sel] + di
        gj = aj[S_sel] + dj
        ok = (gi >= 0) & (gi < shape[0]) & (gj >= 0) & (gj < shape[1])
        nb = np.full(S_sel.size, -1, np.int32)
        nb[ok] = gidx[gi[ok], gj[ok]]
        m = nb >= 0
        if m.any():
            c_list.append(np.flatnonzero(m).astype(np.int64))
            n_list.append(nb[m].astype(np.int64))
    del gidx
    C_all = np.concatenate(c_list); N_all = np.concatenate(n_list)
    cnt = np.bincount(C_all, minlength=S_sel.size)
    mask = (cnt >= min_nb)[C_all]
    C_all = C_all[mask]; N_all = N_all[mask]
    order = np.argsort(C_all, kind='stable')
    C_all = C_all[order]; N_all = N_all[order]
    grp = np.flatnonzero(np.diff(C_all) != 0) + 1
    grp = np.concatenate([[0], grp]).astype(np.int64)
    return dict(Cidx=S_sel[C_all], Nidx=N_all, grp=grp)

def tri_mean(y, T):
    d = y[:, T['Nidx']] - y[:, T['Cidx']]
    t2 = np.add.reduceat(d * d, T['grp'], axis=1)
    return float(np.sqrt(t2).mean())

def rd_score(tri_f, tri_o):
    return float((tri_f - tri_o) / (tri_f + tri_o + EPS))

# =====================================================================
# =====================================================================
def build_vario(XL, YL, n_pts=4000, dmax=500.0, q_pair=120000, p=0.5, seed=77):
    n = XL.size
    rs = np.random.default_rng(seed)
    pts = np.sort(rs.choice(n, min(n_pts, n), replace=False))
    xy = np.column_stack([XL[pts], YL[pts]])
    tree = cKDTree(xy)
    pp = tree.query_pairs(r=dmax, output_type='ndarray')
    if pp.shape[0] < 10:
        raise ValueError('too few pairs (%d), increase dmax' % pp.shape[0])
    if pp.shape[0] > q_pair:
        pp = pp[np.sort(rs.choice(pp.shape[0], q_pair, replace=False))]
    return dict(vi=pts[pp[:, 0]], vj=pts[pp[:, 1]], q=int(pp.shape[0]), p=float(p))

def obs_pair_diff(o, V):
    return np.abs(o[V['vi']] - o[V['vj']]) ** V['p']

def vs_score(y, op, V, chunk=30000):
    y = np.asarray(y, np.float64)
    p = V['p']; tot = 0.0
    for a0 in range(0, V['q'], chunk):
        b0 = min(a0 + chunk, V['q'])
        d = y[:, V['vi'][a0:b0]] - y[:, V['vj'][a0:b0]]
        mp = np.sqrt(np.abs(d)).mean(0) if p == 0.5 else (np.abs(d) ** p).mean(0)
        dd = mp - op[a0:b0]
        tot += float((dd * dd).sum())
    return tot / V['q']

def vs_score_field(f, op, V, chunk=30000):
    f = np.asarray(f, np.float64)
    p = V['p']; tot = 0.0
    for a0 in range(0, V['q'], chunk):
        b0 = min(a0 + chunk, V['q'])
        d = np.abs(f[V['vi'][a0:b0]] - f[V['vj'][a0:b0]]) ** p
        dd = d - op[a0:b0]
        tot += float((dd * dd).sum())
    return tot / V['q']

# =====================================================================
# =====================================================================
def sal_threshold(F):
    v = F[F > THR_FLOOR]
    if v.size == 0:
        return None
    return float(np.percentile(v, 95.0)) / THR_DIV

def field_attrs(F, thr, XX, YY, n_land):
    Fm = np.where(F >= thr, F, 0.0)
    tot = float(Fm.sum())
    if tot <= 0.0:
        return None
    Dm = tot / n_land
    xbar = float((Fm * XX).sum() / tot)
    ybar = float((Fm * YY).sum() / tot)
    lab, n = ndi.label(Fm > 0.0, structure=STRUCT8)
    if n == 0:
        return None
    labf = lab.ravel()
    R = np.bincount(labf, weights=Fm.ravel(), minlength=n + 1)[1:]
    keep = R > 0.0
    if not keep.any():
        return None
    ind = np.arange(1, n + 1)[keep]
    R = R[keep]
    Rmax = ndi.maximum(Fm, lab, index=ind)
    Vn = R / np.maximum(Rmax, EPS)
    V = float((R * Vn).sum() / R.sum())
    Rx = np.bincount(labf, weights=(Fm * XX).ravel(), minlength=n + 1)[1:][keep]
    Ry = np.bincount(labf, weights=(Fm * YY).ravel(), minlength=n + 1)[1:][keep]
    xc = Rx / R
    yc = Ry / R
    r = float((R * np.hypot(xc - xbar, yc - ybar)).sum() / R.sum())
    return dict(D=Dm, V=V, xbar=xbar, ybar=ybar, r=r, nobj=int(R.size))

def sal_of_attrs(am, ao, d):
    if am is None:
        return dict(A=-2.0, S=np.nan, L1=np.nan, L2=np.nan, L=np.nan)
    if ao is None:
        return dict(A=np.nan, S=np.nan, L1=np.nan, L2=np.nan, L=np.nan)
    A = 2.0 * (am['D'] - ao['D']) / (am['D'] + ao['D'])
    S = 2.0 * (am['V'] - ao['V']) / (am['V'] + ao['V'])
    L1 = float(np.hypot(am['xbar'] - ao['xbar'], am['ybar'] - ao['ybar']) / d)
    L2 = 2.0 * abs(am['r'] - ao['r']) / d
    return dict(A=A, S=S, L1=L1, L2=L2, L=L1 + L2)

def build_metric(lat_g, lon_g):
    lat0 = 0.5 * (float(lat_g[0]) + float(lat_g[-1]))
    lon0 = 0.5 * (float(lon_g[0]) + float(lon_g[-1]))
    kx = 111.32 * np.cos(np.deg2rad(lat0))
    XX = np.repeat(((lon_g - lon0) * kx)[None, :], lat_g.size, axis=0)
    YY = np.repeat(((lat_g - lat0) * 110.57)[:, None], lon_g.size, axis=1)
    d = float(np.hypot(XX.max() - XX.min(), YY.max() - YY.min()))
    return XX, YY, d

def grid_from_land(v, H, W, flat):
    F = np.zeros((H, W), np.float64)
    F.ravel()[flat] = v
    return F

def sal_score(field_land, obs_land, XX, YY, d, n_land, H, W, flat, median=True):
    arr = np.asarray(field_land, np.float64)
    if arr.ndim == 2:
        arr = np.median(arr, axis=0) if median else arr.mean(axis=0)
    O2 = grid_from_land(np.asarray(obs_land, np.float64), H, W, flat)
    M2 = grid_from_land(arr, H, W, flat)
    thr_o = sal_threshold(O2)
    ao = field_attrs(O2, thr_o, XX, YY, n_land) if thr_o else None
    thr_m = sal_threshold(M2)
    am = field_attrs(M2, thr_m, XX, YY, n_land) if thr_m else None
    return sal_of_attrs(am, ao, d)

# =====================================================================
# =====================================================================
def pit_fill(y, o, sel, row, rng_u, yc=0.2):
    ys = y[:, sel]
    os_ = o[sel]
    M = ys.shape[0]
    lt = (ys < os_[None, :]).sum(0)
    eq = (ys == os_[None, :]).sum(0)
    Fm = (lt + 0.5 * eq) / M                    # mid-rank CDF at o
    lc = (ys < yc).sum(0)
    ec = (ys == yc).sum(0)
    Fc = (lc + 0.5 * ec) / M                    # F_t(y_c)
    u = rng_u.random(os_.size)
    row[:] = np.where(os_ <= yc, u * Fc, Fm).astype(row.dtype)

def pit_alpha(PI):
    TT = PI.shape[0]
    S = np.sort(np.asarray(PI, np.float64), axis=0)
    tt = (np.arange(1, TT + 1) / (TT + 1.0))[:, None]
    dev = np.abs(S - tt).sum(axis=0)
    return 1.0 - 2.0 * dev / TT

def pit_alpha_from_hist(PN):
    NLc, NB = PN.shape
    M = NB - 1
    T = PN.sum(axis=1).astype(np.float64)
    Cend = np.cumsum(PN, axis=1)
    Cst = np.concatenate([np.zeros((NLc, 1), np.int64), Cend[:, :-1]], axis=1)
    r = np.arange(NB, dtype=np.float64)[None, :]
    a = r / M
    tp1 = T[:, None] + 1.0
    b = a * tp1
    t1 = Cst.astype(np.float64) + 1.0
    t2 = Cend.astype(np.float64)
    j0 = np.clip(np.floor(b), t1 - 1.0, t2)
    nl = j0 - t1 + 1.0
    left = nl * b - (t1 + j0) * nl / 2.0
    nr = t2 - j0
    right = (j0 + 1.0 + t2) * nr / 2.0 - nr * b
    tot = (left + right).sum(axis=1) / tp1[:, 0]
    return 1.0 - 2.0 * tot / T

# =====================================================================
# =====================================================================
def strata_index(obs_dm, pct=None):
    pct = STRATA_PCT if pct is None else pct
    ed = np.percentile(obs_dm, pct)
    binf = np.digitize(obs_dm, ed)
    return [np.nonzero(binf == i)[0] for i in range(len(pct) + 1)]

# =====================================================================
# =====================================================================
def _selftest():
    rng = np.random.default_rng(0)
    n = 400
    o = rng.gamma(0.5, 3.0, size=n)
    o[rng.random(n) < 0.5] = 0.0
    y = np.repeat(o[None, :], 10, axis=0)

    m = point_metrics(y, o, pi=np.arange(n - 1), pj=np.arange(1, n))
    print('perfect ensemble: fair=%.3e  MAE=%.3e  tot=%.6f  A10=%.3f  maxR=%.3f'
          % (m['fair'], m['mae'], m['tot_n'] / m['tot_d'], m['a10_n'] / m['a10_d'],
             m['mr'] / m['mr_o']))

    XL = rng.random(n) * 1000; YL = rng.random(n) * 1000
    V = build_vario(XL, YL, n_pts=200, dmax=400, q_pair=5000)
    op = obs_pair_diff(o, V)
    print('perfect ensemble VS=%.3e (should be 0); single field VS=%.3e'
          % (vs_score(y, op, V), vs_score_field(o, op, V)))

    lat = np.linspace(-40, -20, 40); lon = np.linspace(130, 150, 40)
    XX, YY, d = build_metric(lat, lon)
    H, W = 40, 40
    flat = rng.choice(H * W, n, replace=False)
    ol = np.zeros(n); ol[:] = o
    s = sal_score(np.repeat(ol[None, :], 10, axis=0), ol, XX, YY, d, n, H, W, flat)
    print('perfect ensemble SAL: A=%.3e S=%.3e L=%.3e' % (s['A'], s['S'], s['L']))

    T = build_tri(np.zeros(n, np.int64), np.arange(n, dtype=np.int64), n,
                  ncells=n, min_nb=1, shape=(1, n + 2))
    a = tri_mean(np.repeat(o[None, :], 10, axis=0), T)
    print('perfect ensemble RD=%.3e (should be 0)' % rd_score(a, a))

    PI = rng.random((300, 50))
    print('median alpha of a random PIT=%.4f (about the ceiling at T=300)'
          % float(np.median(pit_alpha(PI))))

if __name__ == '__main__':
    _selftest()
