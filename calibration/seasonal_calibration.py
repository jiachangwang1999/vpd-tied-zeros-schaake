# -*- coding: utf-8 -*-
"""
Seasonally coherent calibration of ensemble rainfall forecasts.

Implements the model of Wang, Zhao, Yang and Robertson (2019, Mon. Wea.
Rev., 147, 3633-3655). Rainfall is power-transformed, and the transformed
forecast and observation are modeled as a bivariate normal whose
parameters are shared by the twelve months of the year,

    mu_f(k) = a + b * mu_o(k),   sigma_f(k) = c + d * sigma_o(k),   rho(k) = r,

with mu_o(k) and sigma_o(k) estimated from the long observed record and the
five parameters fitted by joint censored maximum likelihood over all grid
cells. Calibration is applied cell by cell: the members it returns have the
right distribution at each cell, and no relation between cells.

Usage: python seasonal_calibration.py    (writes params.npz)
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, time, gc, datetime as dt                       # noqa: E402
import numpy as np                                               # noqa: E402
from scipy.optimize import minimize                              # noqa: E402
from scipy.special import ndtr, ndtri                            # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402


NL = 278827                            # land points on the 0.05 degree grid

# Day indices counted from 1991-01-01, the first day of the analysis record.
TR0 = int(os.environ.get('SCC_TR0', '9862'))   # 2018-01-01
TR1 = 12053                            # 2024-01-01, exclusive
TE0, TE1 = 12053, 12784                # 2024-01-01 to 2026-01-01, exclusive
OBS_TEND = 12053                       # end of the analysed record, exclusive
CTRL_T0_NC = 9191                      # 2016-03-01, first day of the forecast file
EPOCH = dt.date(1991, 1, 1)
Z_OBS = 0.2
Z_FC = 0.01
PEXT = 1.0 - 0.01 / 365.0

DATA = config.DATA_DIR
OBS_NC = config.OBS_FILE
CTRL_NC = os.path.join(DATA, 'ecmwf_rainfall_2016_2025.nc')

MODE = os.environ.get('SCC_MODE', 'full').strip().lower()
BOX = tuple(float(v) for v in os.environ.get('SCC_BOX', '147,151,-35,-32').split(','))
NDAY = int(os.environ.get('SCC_NDAY', '731'))
SS = os.environ.get('SCC_SS', '1') == '1'
NMEM = int(os.environ.get('SCC_NMEM', '50'))
SMOKE = os.environ.get('SCC_SMOKE', '0') == '1'
NBLK = int(os.environ.get('SCC_NBLK', '56'))
PROCS = int(os.environ.get('SCC_PROCS', '0')) or max(1, min(12, (os.cpu_count() or 4) - 2))
MLE_MAXIT = int(os.environ.get('SCC_MLE_MAXIT', '300'))
USE_NM = os.environ.get('SCC_NM', '1') == '1'
SELFTEST = os.environ.get('SCC_SELFTEST', '0') == '1'
EM_IT = 12 if SMOKE else 80
OUTDIR = os.environ.get('VPD_CALIB_DIR') or config.CALIB_DIR
BLKDIR = os.path.join(OUTDIR, 'blocks')
os.makedirs(BLKDIR, exist_ok=True)

LOGF = os.path.join(OUTDIR, 'log_scc.txt')
T0 = time.time()
_buf = []

def log(m=''):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(s, flush=True)
    _buf.append(s)
    with open(LOGF, 'w', encoding='utf-8') as f:
        f.write('\n'.join(_buf) + '\n')

# =====================================================================
# =====================================================================
def pw_fwd(z, lam):
    return np.power(np.maximum(z, 0.0), lam)

def pw_inv(w, lam):
    return np.power(np.maximum(w, 0.0), 1.0 / lam)


RAIN_CAP_MM = float(os.environ.get("SCC_RAIN_CAP_MM", "1000"))
if not RAIN_CAP_MM > 0:
    raise ValueError("SCC_RAIN_CAP_MM must be positive (inf disables rejection)")


def sample_scc(f, mf, sf, mo, so, rho, fc_limit, lam_o, nmem, rng, day):
    """SCC §2d. Input f is transformed. Rows are members, columns are cells."""
    from scipy.special import log_ndtr, ndtri_exp

    # GPT 2026-12-18: draw the censored predictor anew for every member.
    # Reserve the previous predictor stream so the other errors and template
    # draws remain paired with the historical experiment.
    low = f <= fc_limit
    count = int(low.sum())
    rng.random(count)
    eps = rng.normal(size=(nmem, f.size))
    capped = np.minimum(f, mf + sf * ndtri(PEXT))
    mean = mo + rho * so * ((capped - mf) / sf)
    scale = so * np.sqrt(np.maximum(1.0 - rho**2, 0.0))
    latent = mean + scale * eps
    if count:
        predictor_rng = np.random.default_rng(331027 + day)
        upper = (fc_limit - mf[low]) / sf[low]
        log_mass = log_ndtr(upper)
        # Work in log space even if the truncated tail is extremely small.
        for member in range(nmem):
            prob = np.maximum(predictor_rng.random(count), np.finfo(float).tiny)
            z = ndtri_exp(np.log(prob) + log_mass)
            latent[member, low] = (mo[low] + rho[low] * so[low] * z
                                   + scale[low] * eps[member, low])
    # GPT 2026-12-18: reject the entire member draw, including its
    # censored predictor. Keep the downstream template RNG unchanged.
    rain = pw_inv(latent, lam_o)
    row, col = np.nonzero(rain > RAIN_CAP_MM)
    if row.size:
        retry = np.random.default_rng([781633, int(day)])
        for _ in range(10000):
            mu = mean[col].copy()
            cens = low[col]
            if cens.any():
                ix = col[cens]
                logp = log_ndtr((fc_limit - mf[ix]) / sf[ix])
                u = np.maximum(retry.random(ix.size), np.finfo(float).tiny)
                mu[cens] = mo[ix] + rho[ix]*so[ix]*ndtri_exp(logp + np.log(u))
            draw = pw_inv(mu + scale[col]*retry.normal(size=row.size), lam_o)
            rain[row, col] = draw
            reject = draw > RAIN_CAP_MM
            if not reject.any():
                break
            row, col = row[reject], col[reject]
        else:
            raise RuntimeError(f"SCC rejection failed: day={day}, cell={col[0]}")
    if not np.isfinite(rain).all():
        raise ValueError(f"Nonfinite SCC rain on day {day}")
    return rain

# =====================================================================
# =====================================================================
_GX, _GW = np.polynomial.legendre.leggauss(20)

def bvn_pdf(zf, zo, r):
    r2 = np.maximum(1.0 - r * r, 1e-12)
    q = (zf * zf - 2.0 * r * zf * zo + zo * zo) / (2.0 * r2)
    return np.exp(-q) / (2.0 * np.pi * np.sqrt(r2))

def bvn_cdf(h, k, r):
    h = np.asarray(h, np.float64)
    k = np.asarray(k, np.float64)
    r = np.clip(np.asarray(r, np.float64), -0.9999, 0.9999)
    base = ndtr(h) * ndtr(k)
    r_e = r[..., None]
    t = 0.5 * r_e * (_GX + 1.0)
    w = 0.5 * r_e * _GW
    den = np.maximum(1.0 - t * t, 1e-12)
    hh = h[..., None]
    kk = k[..., None]
    f = np.exp(-(hh * hh - 2.0 * hh * kk * t + kk * kk) / (2.0 * den)) / np.sqrt(den)
    integ = np.sum(w * f, axis=-1) / (2.0 * np.pi)
    return np.clip(base + integ, 0.0, 1.0)

# =====================================================================
# =====================================================================
def em_censored(w, wc, iters=80, tol=1e-7, cens=None):
    if cens is None:
        cens = w <= wc[None, :]
    wu = np.where(cens, np.nan, w)
    with np.errstate(all='ignore'):
        mu = np.nanmean(wu, axis=0)
    mu = np.where(np.isfinite(mu), mu, wc * 0.5)
    sd = np.nanstd(wu, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    Tn = float(w.shape[0])
    for _ in range(iters):
        beta = (wc - mu) / sd
        phi = np.exp(-0.5 * beta * beta) / np.sqrt(2.0 * np.pi)
        Phi = np.maximum(ndtr(beta), 1e-300)
        lm = phi / Phi
        E1 = mu - sd * lm
        E2 = mu * mu + sd * sd - sd * (wc + mu) * lm
        S1 = np.where(cens, E1[None, :], w).sum(0)
        S2 = np.where(cens, E2[None, :], w * w).sum(0)
        mun = S1 / Tn
        sdn = np.sqrt(np.maximum(S2 / Tn - mun * mun, 1e-12))
        d = max(np.abs(mun - mu).max(), np.abs(sdn - sd).max())
        mu, sd = mun, sdn
        if d < tol:
            break
    return mu, sd

# =====================================================================
# =====================================================================
def negll_scc(p, ow, fw, mo_t, so_t, oc_w, fc_w, o_cen, f_cen):
    a, b, c_, d_, r = p
    if not (np.isfinite(a) and b >= 0.0 and c_ >= 0.0 and d_ >= 0.0
            and 0.0 <= r <= 1.0):
        return 1e12
    sf = c_ + d_ * so_t
    if np.any(sf <= 1e-9):
        return 1e12
    mf = a + b * mo_t
    r2 = max(1.0 - r * r, 1e-12)
    zf = (fw - mf) / sf
    zo = (ow - mo_t) / so_t
    mo_c = mo_t + r * (so_t / sf) * (fw - mf)
    so_c = so_t * np.sqrt(r2)
    mf_c = mf + r * (sf / so_t) * (ow - mo_t)
    sf_c = sf * np.sqrt(r2)
    l_norm = -0.5 * np.log(2.0 * np.pi)
    ll1 = (-np.log(sf) - np.log(so_t) - 0.5 * np.log(r2)
           - (zf * zf - 2.0 * r * zf * zo + zo * zo) / (2.0 * r2))
    ll2 = (np.log(np.maximum(ndtr((oc_w - mo_c) / so_c), 1e-300))
           + l_norm - np.log(sf) - 0.5 * zf * zf)
    ll3 = (np.log(np.maximum(ndtr((fc_w - mf_c) / sf_c), 1e-300))
           + l_norm - np.log(so_t) - 0.5 * zo * zo)
    ll4 = np.log(np.maximum(bvn_cdf((fc_w - mf) / sf, (oc_w - mo_t) / so_t, r), 1e-300))
    ll = np.where(f_cen, np.where(o_cen, ll4, ll3), np.where(o_cen, ll2, ll1))
    if not np.all(np.isfinite(ll)):
        return 1e12
    return -float(ll.sum())

_BOUNDS = [(None, None), (0.0, None), (1e-6, None), (0.0, None), (0.0, 1.0)]

def fit_scc_point(ow, fw, mo_t, so_t, oc_w, fc_w, o_cen, f_cen, x0=None):
    if x0 is None:
        x0 = np.array([0.0, 1.0, 0.05, 1.0, 0.4])
    args = (ow, fw, mo_t, so_t, oc_w, fc_w, o_cen, f_cen)
    bx, bf = np.asarray(x0, np.float64), np.inf
    try:
        r = minimize(negll_scc, x0=bx, bounds=_BOUNDS, method='L-BFGS-B', args=args,
                     options=dict(maxiter=MLE_MAXIT, maxfun=MLE_MAXIT * 4, eps=1e-5))
        if np.isfinite(r.fun):
            bx, bf = np.asarray(r.x, np.float64), float(r.fun)
    except Exception:
        pass
    if USE_NM:
        try:
            r2 = minimize(negll_scc, x0=bx, method='Nelder-Mead', args=args,
                          options=dict(maxiter=150, xatol=1e-4, fatol=1e-4))
            if np.isfinite(r2.fun) and r2.fun < bf:
                bx, bf = np.asarray(r2.x, np.float64), float(r2.fun)
        except Exception:
            pass
    a, b, c_, d_, rr = bx
    return (float(a), float(max(b, 0.0)), float(max(c_, 1e-6)),
            float(max(d_, 0.0)), float(min(max(rr, 0.0), 1.0))), bf

# =====================================================================
# =====================================================================
def cols_of_box():
    import netCDF4 as nc4
    d = nc4.Dataset(OBS_NC)
    la = np.asarray(d.variables['lat_land'][:])
    lo = np.asarray(d.variables['lon_land'][:])
    d.close()
    if MODE == 'full':
        sel = np.arange(NL, dtype=np.int64)
    else:
        x0, x1, y0, y1 = BOX
        sel = np.nonzero((lo >= x0) & (lo <= x1) & (la >= y0) & (la <= y1))[0]
    return sel, la, lo

def read_cols(ncpath, var, r0, r1, cols, CH=256):
    import netCDF4 as nc4
    c0 = int(np.min(cols)); c1 = int(np.max(cols)) + 1
    loc = np.asarray(cols, np.int64) - c0
    out = np.empty((r1 - r0, cols.size), np.float32)
    d = nc4.Dataset(ncpath)
    v = d.variables[var]
    for a in range(r0, r1, CH):
        b = min(a + CH, r1)
        out[a - r0:b - r0] = np.asarray(v[a:b, c0:c1], np.float32)[:, loc]
    d.close()
    return out

def dump_blocks(ncpath, var, r0, r1, nblk, tag, cols):
    import netCDF4 as nc4
    d = nc4.Dataset(ncpath)
    v = d.variables[var]
    c0 = int(np.min(cols)); c1 = int(np.max(cols)) + 1
    loc = np.asarray(cols, np.int64) - c0
    ncol_tot = int(cols.size)
    edges = np.zeros(nblk + 1, np.int64)
    for j in range(nblk + 1):
        edges[j] = ncol_tot * j // nblk
    edges[nblk] = ncol_tot
    arrs = [np.lib.format.open_memmap(
        os.path.join(BLKDIR, '%s_b%03d.npy' % (tag, j)), mode='w+', dtype=np.float32,
        shape=(int(r1 - r0), int(edges[j + 1] - edges[j]))) for j in range(nblk)]
    CH = 256
    for a in range(r0, r1, CH):
        b = min(a + CH, r1)
        blk = np.asarray(v[a:b, c0:c1], np.float32)[:, loc]
        for j in range(nblk):
            arrs[j][a - r0:b - r0, :] = blk[:, edges[j]:edges[j + 1]]
        del blk
    for j in range(nblk):
        arrs[j].flush()
    d.close()
    return edges

def month_of_days(t0, n):
    return np.array([(EPOCH + dt.timedelta(days=int(t0 + i))).month
                     for i in range(n)], np.int64)

MON_ALL = None

def _mon_all():
    global MON_ALL
    if MON_ALL is None:
        MON_ALL = (month_of_days(0, OBS_TEND), month_of_days(TR0, TR1 - TR0))
    return MON_ALL

# =====================================================================
# =====================================================================
# GPT 2026-12-18: solve the left-censored normal likelihood for each
# month. b=(threshold-mu)/sigma. Profile sigma analytically at fixed b.
def profile_month(w, wc, cens):
    from scipy.special import log_ndtr
    v = np.where(cens, 0., w.astype(float) - wc)
    n = (~cens).sum(axis=0)
    c = len(w) - n
    d = v.sum(axis=0) / np.maximum(n, 1)
    d2 = (v*v).sum(axis=0) / np.maximum(n, 1)
    lower, upper = np.full_like(d, -100.), np.full_like(d, 10.)
    for _ in range(48):
        b = (lower + upper) / 2
        t = np.sqrt((b*d)**2 + 4*d2)
        sd = np.where(b >= 0, (b*d+t)/2, 2*d2/np.maximum(t-b*d, 1e-25))
        score = c*np.exp(-b*b/2-log_ndtr(b))/np.sqrt(2*np.pi) - n*(b+d/np.maximum(sd,1e-25))
        lower = np.where(score > 0, b, lower)
        upper = np.where(score > 0, upper, b)
    mu = wc - sd*b
    fallback = (n == 0) | (b <= -99.99) | (b >= 9.99) | ~(sd > 0)
    if fallback.any():
        # Fully censored data have no unique finite MLE. Preserve the
        # previous approximation here and record the mask for exclusion.
        m0, s0 = em_censored(w[:, fallback], wc[fallback], iters=EM_IT, cens=cens[:, fallback])
        mu[fallback], sd[fallback] = m0, s0
    return mu, sd, fallback


def process_block(arg):
    (j, c0, c1, lam_o, lam_f) = arg
    out_fn = os.path.join(BLKDIR, 'par_profile_v1_b%03d.npz' % j)
    if os.path.exists(out_fn):
        return (j, 'skip', 0.0)
    t0 = time.time()
    nb = c1 - c0
    mon_all, mon_tr = _mon_all()
    wc_o = np.float64(Z_OBS) ** lam_o
    wc_f = np.float64(Z_FC) ** lam_f

    obs = np.load(os.path.join(BLKDIR, 'obs_b%03d.npy' % j))        # (OBS_TEND, nb) f32
    Ow_all = pw_fwd(obs, lam_o)
    muo = np.zeros((12, nb)); sdo = np.zeros((12, nb))
    fallback = np.zeros((12, nb), bool)
    wcv = np.full(nb, wc_o)
    for k in range(1, 13):
        rl = np.nonzero(mon_all == k)[0]
        muo[k - 1], sdo[k - 1], fallback[k - 1] = profile_month(
            Ow_all[rl], wcv,
            cens=(obs[rl] <= np.float32(Z_OBS)))
    ow_tr = np.ascontiguousarray(Ow_all[TR0:TR1])
    o_cen = np.ascontiguousarray(obs[TR0:TR1] <= np.float32(Z_OBS))
    del Ow_all, obs
    gc.collect()

    fcw = np.load(os.path.join(BLKDIR, 'fcw1_b%03d.npy' % j))
    f_cen = fcw <= np.float32(Z_FC)
    fw_tr = pw_fwd(fcw, lam_f)
    del fcw
    gc.collect()

    mi = mon_tr - 1
    Par = np.zeros((nb, 5), np.float64)
    Nll = np.full(nb, np.nan)
    ocv = np.full(ow_tr.shape[0], wc_o)
    fcv = np.full(ow_tr.shape[0], wc_f)
    for i in range(nb):
        Par[i], Nll[i] = fit_scc_point(
            np.asarray(ow_tr[:, i], np.float64), np.asarray(fw_tr[:, i], np.float64),
            muo[mi, i], sdo[mi, i], ocv, fcv, o_cen[:, i], f_cen[:, i])
    np.savez(out_fn, cols=np.arange(c0, c1), muo=muo.astype(np.float32),
             sdo=sdo.astype(np.float32), par=Par, nll=Nll, fallback=fallback)
    return (j, 'ok', time.time() - t0)

# =====================================================================
def selftest():
    log('=== SELFTEST ===')
    rng = np.random.default_rng(0)
    from scipy.stats import multivariate_normal as mvn
    err = 0.0
    for _ in range(40):
        h, k, r = rng.normal(0, 1), rng.normal(0, 1), rng.uniform(-0.95, 0.95)
        v1 = float(bvn_cdf(np.array([h]), np.array([k]), np.array([r]))[0])
        v2 = float(mvn.cdf([h, k], mean=[0, 0], cov=[[1, r], [r, 1]]))
        err = max(err, abs(v1 - v2))
    log('  bivariate normal CDF, max error %.2e' % err)
    z = np.array([0.0, 0.01, 1.0, 50.0])
    log('  power transform round trip, max error %.2e' % np.abs(pw_inv(pw_fwd(z, 0.3), 0.3) - z).max())
    T = 200
    p = (0.0, 1.0, 0.05, 1.0, 0.4)
    mo = np.full(T, 0.5); so = np.full(T, 0.3)
    ow = rng.normal(0.6, 0.4, T); fw = rng.normal(0.5, 0.4, T)
    v = negll_scc(p, ow, fw, mo, so, np.full(T, -1.0), np.full(T, -2.0),
                  np.zeros(T, bool), np.zeros(T, bool))
    log('  log-likelihood of an uncensored pair -ll=%.3f, finite: %s' % (v, np.isfinite(v)))
    log('=== self-test finished ===')

def main():
    if SELFTEST:
        selftest()
        return
    import lambda_mle as S
    log('SCC(pow + joint censored MLE)  mode=%s' % MODE)
    log('output directory %s' % OUTDIR)

    sel, la, lo = cols_of_box()
    M = sel.size
    log('%d grid points (mode=%s)' % (M, MODE))

    lam_fn = os.path.join(OUTDIR, 'lambda.json')
    if os.path.exists(lam_fn):
        lj = json.load(open(lam_fn, encoding='utf-8'))
        lam_o, lam_f = float(lj['lam_o']), float(lj['lam_f'])
        log('lambda from cache: lam_o=%.6f lam_f=%.6f' % (lam_o, lam_f))
    else:
        t = time.time()
        rng = np.random.default_rng(12345)
        nsub = min(M, int(os.environ.get('SCC_LAMSUB', '30000')))
        sub = np.sort(rng.choice(M, size=nsub, replace=False))
        cs = sel[sub]
        o_sub = read_cols(OBS_NC, 'rainfall', TR0, TR1, cs)
        f_sub = read_cols(CTRL_NC, 'ecmwf_tp', TR0 - CTRL_T0_NC, TR1 - CTRL_T0_NC, cs)
        lam_o, lam_f = S.fit_region_lambda(o_sub.astype(np.float64), f_sub.astype(np.float64))
        del o_sub, f_sub
        json.dump({'lam_o': float(lam_o), 'lam_f': float(lam_f), 'nsub': int(nsub),
                   'window': [TR0, TR1]}, open(lam_fn, 'w', encoding='utf-8'), indent=1)
        log('lambda, regionally: lam_o=%.6f lam_f=%.6f (%d samples, %.1f s)'
            % (lam_o, lam_f, nsub, time.time() - t))

    meta_fn = os.path.join(BLKDIR, '_meta.json')
    sig = '%d_%d_%d' % (NBLK, M, int(sel[0]) if M else -1)
    ok_prev = (os.path.exists(meta_fn)
               and json.load(open(meta_fn, encoding='utf-8')).get('sig') == sig
               and all(os.path.exists(os.path.join(BLKDIR, '%s_b%03d.npy' % (tg, j)))
                       for j in range(NBLK) for tg in ('obs', 'fcw1')))
    if ok_prev:
        edges = np.asarray(json.load(open(meta_fn, encoding='utf-8'))['edges'], np.int64)
        log('transformed data found on disk (%d blocks)' % NBLK)
    else:
        log('transforming the data (%d blocks, %d columns)' % (NBLK, M))
        t = time.time()
        edges = dump_blocks(OBS_NC, 'rainfall', 0, OBS_TEND, NBLK, 'obs', sel)
        dump_blocks(CTRL_NC, 'ecmwf_tp', TR0 - CTRL_T0_NC, TR1 - CTRL_T0_NC,
                    NBLK, 'fcw1', sel)
        json.dump({'sig': sig, 'edges': edges.tolist()},
                  open(meta_fn, 'w', encoding='utf-8'))
        log('transformation done in %.1f min' % ((time.time() - t) / 60))

    tasks = [(j, int(edges[j]), int(edges[j + 1]), float(lam_o), float(lam_f))
             for j in range(NBLK)]
    log('fitting block by block: %d blocks on %d processes' % (NBLK, PROCS))
    t = time.time()
    if PROCS > 1:
        import multiprocessing as mp
        with mp.Pool(PROCS) as pool:
            done = 0
            for j, st, sec in pool.imap_unordered(process_block, tasks):
                done += 1
                log('  block %03d %-4s %.1f s   (%d/%d, %.1f min so far)'
                    % (j, st, sec, done, NBLK, (time.time() - t) / 60))
    else:
        for a in tasks:
            j, st, sec = process_block(a)
            log('  block %03d %-4s %.1f s' % (j, st, sec))
    log('fitting done in %.1f min' % ((time.time() - t) / 60))

    par = np.zeros((M, 5)); muo = np.zeros((12, M)); sdo = np.zeros((12, M))
    for j in range(NBLK):
        z = np.load(os.path.join(BLKDIR, 'par_profile_v1_b%03d.npz' % j))
        cols = z['cols']
        if j == 0: fallback = np.zeros((12, M), bool)
        fallback[:, cols] = z['fallback']
        par[cols] = z['par']
        muo[:, cols] = z['muo']; sdo[:, cols] = z['sdo']
    log('parameters collected: median b %.3f, d %.3f, r %.3f'
        % (np.median(par[:, 1]), np.median(par[:, 3]), np.median(par[:, 4])))
    np.savez(os.path.join(OUTDIR, 'params.npz'), par=par, muo=muo, sdo=sdo,
             cols=sel, lam_o=lam_o, lam_f=lam_f, fallback=fallback, solver="profile_v1")

    # Write only the validation inputs. The production replay samples the
    # calibrated members and uses the seasonal date table in template_sampling.
    assert MODE == 'full' and NDAY == 731 and NMEM == 50
    np.save(os.path.join(OUTDIR, 'obs_te.npy'),
            read_cols(OBS_NC, 'rainfall', TE0, TE1, sel))
    np.save(os.path.join(OUTDIR, 'fc_te.npy'),
            read_cols(CTRL_NC, 'ecmwf_tp', TE0 - CTRL_T0_NC, TE1 - CTRL_T0_NC, sel))

if __name__ == '__main__':
    import multiprocessing as mp
    mp.freeze_support()
    main()
