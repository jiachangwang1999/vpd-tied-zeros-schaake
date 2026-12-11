# -*- coding: utf-8 -*-
"""
Field diagnostics of the calibration and of the shuffled ensemble.

Reproduces the generation of the calibrated members and of the shuffled
ones and records the spatial indices that separate them (VAR1, RD, VS).
Used to show that the calibration and the ordering are two distinct steps,
and that the ordering leaves the marginal of every cell unchanged.
"""
import os, sys, json, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import numpy as np

OUT = config.CALIB_DIR
OBS_NC = config.OBS_FILE
NDAY = 731
NMEM = 50
SEED = 1234

ANCHOR = dict(SCC_var1=64.80885322366746, SS_var1=13.989339625569556,
              fair=0.8189927608720856, obs_var1=0.19965334224898768)

G = {}

def _log(msg):
    print(msg, flush=True)

def _load_geo():
    import netCDF4 as nc4
    d = nc4.Dataset(OBS_NC)
    la = np.asarray(d.variables['lat_land'][:], np.float64)
    lo = np.asarray(d.variables['lon_land'][:], np.float64)
    d.close()
    return la, lo

def _build_var1_pairs(la, lo):
    ai = np.rint((la + 90) / 0.05).astype(np.int64)
    aj = np.rint((lo + 180) / 0.05).astype(np.int64)
    key = {(int(ai[i]), int(aj[i])): i for i in range(la.size)}
    pairs = []
    for i in range(la.size):
        for kk in ((int(ai[i]), int(aj[i]) + 1), (int(ai[i]) + 1, int(aj[i]))):
            j = key.get(kk)
            if j is not None:
                pairs.append((i, j))
    pairs = np.array(pairs, np.int64)
    rp = np.random.default_rng(99)
    if pairs.shape[0] > 20000:
        pairs = pairs[np.sort(rp.choice(pairs.shape[0], 20000, replace=False))]
    return pairs[:, 0].copy(), pairs[:, 1].copy()

def _build_tri(la, lo):
    from calibration_metrics import build_tri
    ai = np.rint((la + 90) / 0.05).astype(np.int64)
    aj = np.rint((lo + 180) / 0.05).astype(np.int64)
    return build_tri(ai, aj, la.size, ncells=20000, min_nb=4, seed=77)

def _build_vario(la, lo):
    from calibration_metrics import build_vario
    R = 6371.0
    x = np.radians(lo) * R * np.cos(np.radians(-27.0))
    y = np.radians(la) * R
    V = build_vario(x, y, n_pts=4000, dmax=500.0, q_pair=120000, p=0.5, seed=77)
    V2 = dict(V); V2['p'] = 2.0
    return V, V2

def _init(cfg):
    global G
    import seasonal_calibration as F
    G = dict(F=F, M=int(cfg['M']), NMEM=int(cfg['NMEM']), NDAY=int(cfg['NDAY']))
    G['obs'] = np.load(cfg['obs_te'], mmap_mode='r')
    G['fc'] = np.load(cfg['fc_te'], mmap_mode='r')
    z = np.load(cfg['params'])
    par = np.asarray(z['par'], np.float64)
    muo = np.asarray(z['muo'], np.float64)
    sdo = np.asarray(z['sdo'], np.float64)
    a_, b_, c_, d_, r_ = par[:, 0], par[:, 1], par[:, 2], par[:, 3], par[:, 4]
    G['mf'] = a_[None, :] + b_[None, :] * muo
    G['sf'] = np.maximum(c_[None, :] + d_[None, :] * sdo, 1e-6)
    G['rho'] = np.clip(r_, 0.0, 0.9999)
    G['muo'] = muo
    G['sdo'] = sdo
    G['lam_o'] = float(z['lam_o'])
    G['lam_f'] = float(z['lam_f'])
    G['mon'] = F.month_of_days(F.TE0, int(cfg['NDAY']))
    G['pool_dir'] = cfg['pool_dir']
    G['pool'] = {}
    G['pi'] = np.asarray(cfg['pi'], np.int64)
    G['pj'] = np.asarray(cfg['pj'], np.int64)
    G['tri'] = cfg['tri']
    G['V'] = cfg['V']
    G['V2'] = cfg['V2']

def _pool(k):
    p = G['pool'].get(k)
    if p is None:
        p = np.load(os.path.join(G['pool_dir'], 'pool_%02d.npy' % k), mmap_mode='r')
        G['pool'][k] = p
    return p

def _var1(z):
    return float(((z[:, G['pi']] - z[:, G['pj']]) ** 2).mean())

def _rd(z):
    T = G['tri']
    d = z[:, T['Nidx']] - z[:, T['Cidx']]
    t2 = np.add.reduceat(d * d, T['grp'], axis=1)
    return float(np.sqrt(t2).mean())

def _vs(z, op, V, chunk=30000):
    p = V['p']
    tot = 0.0
    for a0 in range(0, V['q'], chunk):
        b0 = min(a0 + chunk, V['q'])
        d = z[:, V['vi'][a0:b0]] - z[:, V['vj'][a0:b0]]
        if p == 0.5:
            mp = np.sqrt(np.abs(d)).mean(0)
        else:
            mp = (np.abs(d) ** p).mean(0)
        dd = mp - op[a0:b0]
        tot += float((dd * dd).sum())
    return tot / V['q']

def _day(t):
    F = G['F']; M = G['M']; NMEM = G['NMEM']
    from scipy.special import ndtr, ndtri
    wc_f = float(F.Z_FC) ** G['lam_f']
    rng = np.random.default_rng(SEED + t)
    k = int(G['mon'][t]); kk = k - 1
    o = np.asarray(G['obs'][t], np.float64)

    f = F.pw_fwd(np.asarray(G['fc'][t], np.float64), G['lam_f'])
    mf = G['mf'][kk]; sf = G['sf'][kk]; rr = G['rho']
    mo_t = G['muo'][kk]; so_t = G['sdo'][kk]
    np.minimum(f, mf + sf * ndtri(F.PEXT), out=f)
    low = f <= wc_f
    if low.any():
        u = rng.random(int(low.sum())) * np.maximum(ndtr((wc_f - mf[low]) / sf[low]), 1e-12)
        f[low] = mf[low] + sf[low] * ndtri(np.maximum(u, 1e-12))
    mu_c = mo_t + rr * (so_t / sf) * (f - mf)
    sd_c = so_t * np.sqrt(np.maximum(1.0 - rr ** 2, 0.0))
    y = F.pw_inv(mu_c[None, :] + sd_c[None, :]
                 * rng.normal(size=(NMEM, M)), G['lam_o'])
    np.maximum(y, 0.0, out=y)
    ys = np.sort(y, axis=0)

    P = _pool(k)
    oi = rng.choice(P.shape[0], size=NMEM, replace=False)
    Tt = np.asarray(P[oi], np.float64)
    Tt += rng.random((NMEM, M)) * 1e-6
    order = np.argsort(Tt, axis=0, kind='stable')
    ysh = np.empty_like(y)
    np.put_along_axis(ysh, order, ys, axis=0)

    wj = (2.0 * np.arange(1, NMEM + 1) - NMEM - 1).astype(np.float64)
    den = float(NMEM * (NMEM - 1))
    dv = o[G['V']['vi']] - o[G['V']['vj']]
    op5 = np.abs(dv) ** 0.5
    op2 = np.abs(dv) ** 2.0

    out = {}
    for nm, yy in (('SCC', y), ('SS', ysh)):
        e1 = np.abs(yy - o[None, :]).mean(0)
        e2 = 2.0 * (wj @ np.sort(yy, axis=0)) / den
        out[nm] = dict(
            var1=_var1(yy),
            rd=float((_rd(yy) - _rd(o[None, :]))
                     / (_rd(yy) + _rd(o[None, :]) + 1e-12)),
            vs5=_vs(yy, op5, G['V']),
            vs2=_vs(yy, op2, G['V2']),
            fair=float(e1.mean() - 0.5 * e2.mean()))
    out['obs'] = dict(var1=_var1(o[None, :]), rd_raw=_rd(o[None, :]),
                      vs5=0.0, vs2=0.0)
    out['wet'] = float((o > 0.2).mean())
    out['rain'] = float(o.mean())
    del y, ys, ysh, f, mu_c, sd_c
    return t, out

def _run_subset(ts):
    return [_day(int(t)) for t in ts]

def main():
    t0 = time.time()
    import seasonal_calibration as F
    import multiprocessing as mp

    la, lo = _load_geo()
    _log('land points: %d' % la.size)

    pi, pj = _build_var1_pairs(la, lo)
    _log('VAR1 adjacent pairs: %d' % pi.size)
    tri = _build_tri(la, lo)
    _log('RD centers %d, center-neighbor pairs %d' % (tri['grp'].size, tri['Nidx'].size))
    V, V2 = _build_vario(la, lo)
    _log('VS pairs: %d' % V['q'])

    cfg = dict(M=int(F.NL), NMEM=NMEM, NDAY=NDAY,
               obs_te=os.path.join(OUT, 'obs_te.npy'),
               fc_te=os.path.join(OUT, 'fc_te.npy'),
               params=os.path.join(OUT, 'params.npz'),
               pool_dir=os.path.join(OUT, 'pool'),
               pi=pi.tolist(), pj=pj.tolist(), tri=tri, V=V, V2=V2)

    _init(cfg)
    res = [None] * NDAY

    PROCS = int(os.environ.get('DIAG_SCC_PROCS', '0')) or max(1, min(10, (os.cpu_count() or 4) - 3))
    _log('processes: %d' % PROCS)
    chunks = [np.arange(t, NDAY, PROCS) for t in range(PROCS)]
    if PROCS > 1:
        with mp.get_context('spawn').Pool(PROCS, initializer=_init, initargs=(cfg,)) as pool:
            for i, part in enumerate(pool.imap_unordered(_run_subset, chunks)):
                for t, outd in part:
                    res[t] = outd
                _log('  block %d of %d done (%.1f min)' % (i + 1, PROCS, (time.time() - t0) / 60))
    else:
        for t, outd in _run_subset(chunks[0]):
            res[t] = outd

    def arr(nm, key):
        return np.array([res[t][nm][key] for t in range(NDAY)], np.float64)

    v_scc, v_ss, v_obs = arr('SCC', 'var1'), arr('SS', 'var1'), arr('obs', 'var1')
    rd_scc, rd_ss = arr('SCC', 'rd'), arr('SS', 'rd')
    vs5_scc, vs5_ss = arr('SCC', 'vs5'), arr('SS', 'vs5')
    vs2_scc, vs2_ss = arr('SCC', 'vs2'), arr('SS', 'vs2')
    fair_scc, fair_ss = arr('SCC', 'fair'), arr('SS', 'fair')
    wet = np.array([res[t]['wet'] for t in range(NDAY)])

    chk = dict(
        scc_var1=float(np.nanmean(v_scc)), ss_var1=float(np.nanmean(v_ss)),
        obs_var1=float(np.nanmean(v_obs)),
        fair=float(np.nanmean(fair_scc)),
        fair_ss=float(np.nanmean(fair_ss)))
    chk['d_scc'] = abs(chk['scc_var1'] - ANCHOR['SCC_var1'])
    chk['d_ss'] = abs(chk['ss_var1'] - ANCHOR['SS_var1'])
    chk['d_fair'] = abs(chk['fair'] - ANCHOR['fair'])
    chk['pass'] = bool(chk['d_scc'] < 1e-3 and chk['d_ss'] < 1e-3
                       and chk['d_fair'] < 1e-4)

    def m(x):
        return float(np.nanmean(x))

    pool_tbl = {
        'VAR1': dict(obs=m(v_obs), scc=m(v_scc), ss=m(v_ss),
                     ratio_ss_obs=m(v_ss) / max(m(v_obs), 1e-12)),
        'RD': dict(scc=m(rd_scc), ss=m(rd_ss)),
        'VS_p0.5': dict(scc=m(vs5_scc), ss=m(vs5_ss)),
        'VS_p2': dict(scc=m(vs2_scc), ss=m(vs2_ss)),
    }

    q = np.percentile(wet, [25, 50, 75])
    layers = {}
    for nm, msk in (('driest 25 pct', wet <= q[0]), ('second 25 pct', (wet > q[0]) & (wet <= q[1])),
                    ('third 25 pct', (wet > q[1]) & (wet <= q[2])), ('wettest 25 pct', wet > q[2])):
        layers[nm] = dict(n=int(msk.sum()),
                          obs=m(v_obs[msk]), scc=m(v_scc[msk]), ss=m(v_ss[msk]),
                          rd_scc=m(rd_scc[msk]), rd_ss=m(rd_ss[msk]),
                          vs2_scc=m(vs2_scc[msk]), vs2_ss=m(vs2_ss[msk]),
                          vs5_scc=m(vs5_scc[msk]), vs5_ss=m(vs5_ss[msk]),
                          ratio=m(v_ss[msk]) / max(m(v_obs[msk]), 1e-12))

    out = dict(meta=dict(n_day=NDAY, nmem=NMEM, n_pairs=int(pi.size),
                         n_cells=int(tri['grp'].size), n_vpair=int(V['q']),
                         minutes=(time.time() - t0) / 60.0),
               anchor=chk, pooled=pool_tbl, layers=layers)

    with open(os.path.join(config.WORK_DIR, 'field_indices.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    np.savez(os.path.join(config.WORK_DIR, 'field_indices.npz'),
             var1_obs=v_obs, var1_scc=v_scc, var1_ss=v_ss,
             rd_scc=rd_scc, rd_ss=rd_ss,
             vs5_scc=vs5_scc, vs5_ss=vs5_ss, vs2_scc=vs2_scc, vs2_ss=vs2_ss,
             fair_scc=fair_scc, fair_ss=fair_ss, wet=wet)

    _log('')
    _log('===== anchor check =====')
    _log('  calibration VAR1  reproduced %.5f  expected %.5f  diff %.2e'
         % (chk['scc_var1'], ANCHOR['SCC_var1'], chk['d_scc']))
    _log('  shuffled     VAR1  reproduced %.5f  expected %.5f  diff %.2e'
         % (chk['ss_var1'], ANCHOR['SS_var1'], chk['d_ss']))
    _log('  fair CRPS         reproduced %.6f  expected %.6f  diff %.2e'
         % (chk['fair'], ANCHOR['fair'], chk['d_fair']))
    _log('  result: %s' % ('passed' if chk['pass'] else 'FAILED, results not usable'))
    _log('')
    _log('===== pooled scores =====')
    _log('%-10s %12s %12s %10s' % ('metric', 'calibration', 'shuffled', 'ratio'))
    _log('%-10s %12.4f %12.4f %10.1f' % ('VAR1', m(v_scc), m(v_ss),
                                         m(v_ss) / max(m(v_obs), 1e-12)))
    _log('%-10s %12.4f %12.4f %10s' % ('RD', m(rd_scc), m(rd_ss), '-'))
    _log('%-10s %12.4f %12.4f %10s' % ('VS p=0.5', m(vs5_scc), m(vs5_ss), '-'))
    _log('%-10s %12.4f %12.4f %10s' % ('VS p=2', m(vs2_scc), m(vs2_ss), '-'))
    _log('%-10s %12.4f %12s %10s' % ('observed', m(v_obs), '-', '-'))
    _log('')
    for nm, d in layers.items():
        _log('[%-6s] n=%3d  VAR1 obs %7.4f SCC %8.3f SS %8.3f (%5.1fx) | '
             'RD %+.3f→%+.3f | VS2 %9.2f→%9.2f'
             % (nm, d['n'], d['obs'], d['scc'], d['ss'], d['ratio'],
                d['rd_scc'], d['rd_ss'], d['vs2_scc'], d['vs2_ss']))
    _log('')
    _log('done in %.1f min -> field_diagnostics.json' % ((time.time() - t0) / 60))

if __name__ == '__main__':
    main()
