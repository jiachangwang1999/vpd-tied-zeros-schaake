# -*- coding: utf-8 -*-
"""
The orderings of the tied zeros, compared on one calibrated ensemble.

Four configurations share the calibration, the template pool, the number of
members and the test period; only the rule that breaks the ties changes:

    calibrated   the calibrated members, without ordering
    random       tied zeros ordered by random numbers
    surrounding  tied zeros ordered by the rainfall around the cell
    vpd          tied zeros ordered by the vapor pressure deficit

Writes the spatial indices of each configuration to JSON.
"""
import os, sys, json, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import field_diagnostics as DR

POOL_OLD = os.path.join(DR.OUT, 'pool')
POOL_NEW = config.POOL_DIR
NDAY = DR.NDAY
NMEM = DR.NMEM
SEED = DR.SEED

ANCHOR = dict(SS_old_var1=13.989339625569556, SCC_var1=64.80885322366746)

G = {}

def _log(m):
    print(m, flush=True)

def _init(cfg):
    global G
    DR._init(cfg)
    G = dict(DR.G)
    G['po_old'] = {}
    G['po_new'] = {}
    G['pv_new'] = {}

def _f(d, dd, k, name):
    a = d.get(k)
    if a is None:
        a = np.load(os.path.join(dd, name % k), mmap_mode='r')
        d[k] = a
    return a

def _metrics(yy, o, op5, op2, wj, den):
    e1 = np.abs(yy - o[None, :]).mean(0)
    e2 = 2.0 * (wj @ np.sort(yy, axis=0)) / den
    v5, v2 = _vs_both(yy, op5, op2)
    return dict(var1=DR._var1(yy),
                rd=float((DR._rd(yy) - DR._rd(o[None, :]))
                         / (DR._rd(yy) + DR._rd(o[None, :]) + 1e-12)),
                vs5=v5, vs2=v2,
                fair=float(e1.mean() - 0.5 * e2.mean()))

def _vs_both(z, op5, op2, chunk=30000):
    V = G['V']
    t5 = 0.0
    t2 = 0.0
    for a0 in range(0, V['q'], chunk):
        b0 = min(a0 + chunk, V['q'])
        d = z[:, V['vi'][a0:b0]] - z[:, V['vj'][a0:b0]]
        ad = np.abs(d)
        m5 = np.sqrt(ad).mean(0)
        m2 = (ad * ad).mean(0)
        d5 = m5 - op5[a0:b0]
        d2 = m2 - op2[a0:b0]
        t5 += float((d5 * d5).sum())
        t2 += float((d2 * d2).sum())
    q = V['q']
    return t5 / q, t2 / q

def _day(t):
    F = DR.G['F']; M = DR.G['M']
    from scipy.special import ndtr, ndtri
    wc_f = float(F.Z_FC) ** DR.G['lam_f']
    k = int(DR.G['mon'][t]); kk = k - 1
    o = np.asarray(DR.G['obs'][t], np.float64)

    rng = np.random.default_rng(SEED + t)
    f = F.pw_fwd(np.asarray(DR.G['fc'][t], np.float64), DR.G['lam_f'])
    mf = DR.G['mf'][kk]; sf = DR.G['sf'][kk]; rr = DR.G['rho']
    mo_t = DR.G['muo'][kk]; so_t = DR.G['sdo'][kk]
    np.minimum(f, mf + sf * ndtri(F.PEXT), out=f)
    low = f <= wc_f
    if low.any():
        u = rng.random(int(low.sum())) * np.maximum(ndtr((wc_f - mf[low]) / sf[low]), 1e-12)
        f[low] = mf[low] + sf[low] * ndtri(np.maximum(u, 1e-12))
    mu_c = mo_t + rr * (so_t / sf) * (f - mf)
    sd_c = so_t * np.sqrt(np.maximum(1.0 - rr ** 2, 0.0))
    y = F.pw_inv(mu_c[None, :] + sd_c[None, :]
                 * rng.normal(size=(NMEM, M)), DR.G['lam_o'])
    np.maximum(y, 0.0, out=y)
    ys = np.sort(y, axis=0)

    Po = _f(G['po_old'], POOL_OLD, k, 'pool_%02d.npy')
    oi_o = rng.choice(Po.shape[0], size=NMEM, replace=False)
    Tt_o = np.asarray(Po[oi_o], np.float64)
    Tt_o += rng.random((NMEM, M)) * 1e-6
    order_o = np.argsort(Tt_o, axis=0, kind='stable')

    rng2 = np.random.default_rng(SEED + t + 777)
    Pn = _f(G['po_new'], POOL_NEW, k, 'pool_%02d.npy')
    Vn = _f(G['pv_new'], POOL_NEW, k, 'vpdp_%02d.npy')
    oi_n = rng2.choice(Pn.shape[0], size=NMEM, replace=False)
    Tt = np.asarray(Pn[oi_n], np.float64)
    Vp = np.asarray(Vn[oi_n], np.float64)
    rnd = rng2.random((NMEM, M))

    order_n = np.argsort(Tt + rnd * 1e-6, axis=0, kind='stable')
    is0 = (Tt == 0.0)
    sec = np.where(is0, -Vp, 0.0) + rnd * 1e-9
    order_v = np.lexsort((sec, Tt), axis=0)

    k0 = is0.sum(0)
    m0 = (ys == 0.0).sum(0)

    pos0 = np.arange(NMEM)[:, None] < k0[None, :]
    if not np.array_equal(order_v[~pos0], order_n[~pos0]):
        raise RuntimeError('t=%d: order of the non-zero ranks differs, implementation error' % t)
    n_eff = np.maximum(0, k0 - m0)
    n_flip = (order_v != order_n).any(0)

    ysh_o = np.empty_like(y); np.put_along_axis(ysh_o, order_o, ys, axis=0)
    ysh_n = np.empty_like(y); np.put_along_axis(ysh_n, order_n, ys, axis=0)
    ysh_v = np.empty_like(y); np.put_along_axis(ysh_v, order_v, ys, axis=0)
    n_chg = (ysh_v != ysh_n).any(0)

    V = G['V']
    dv = o[V['vi']] - o[V['vj']]
    op5 = np.sqrt(np.abs(dv))
    op2 = dv * dv

    wj = (2.0 * np.arange(1, NMEM + 1) - NMEM - 1).astype(np.float64)
    den = float(NMEM * (NMEM - 1))

    out = {}
    for nm, yy in (('SCC', y), ('SS_old', ysh_o), ('SS_new', ysh_n), ('SS_VPD', ysh_v)):
        out[nm] = _metrics(yy, o, op5, op2, wj, den)
    out['obs'] = dict(var1=DR._var1(o[None, :]), rd_raw=DR._rd(o[None, :]))
    out['diag'] = dict(wet=float((o > 0.2).mean()), rain=float(o.mean()),
                       k0_med=float(np.median(k0)), m0_med=float(np.median(m0)),
                       k0_mean=float(k0.mean()), m0_mean=float(m0.mean()),
                       n_eff_sum=int(n_eff.sum()),
                       n_eff_mean=float(n_eff.mean()),
                       n_flip_frac=float(n_flip.mean()),
                       n_chg_frac=float(n_chg.mean()),
                       zero_cell_frac=float((k0 > 0).mean()))
    del y, ys, ysh_o, ysh_n, ysh_v, f, mu_c, sd_c, Tt, Tt_o, Vp, sec
    return t, out

def _run_subset(ts):
    return [_day(int(t)) for t in ts]

def main():
    t0 = time.time()
    import seasonal_calibration as F
    import multiprocessing as mp

    la, lo = DR._load_geo()
    pi, pj = DR._build_var1_pairs(la, lo)
    tri = DR._build_tri(la, lo)
    V, V2 = DR._build_vario(la, lo)
    _log('land points %d, adjacent pairs %d, RD centers %d, VS pairs %d'
         % (la.size, pi.size, tri['grp'].size, V['q']))

    cfg = dict(M=int(F.NL), NMEM=NMEM, NDAY=NDAY,
               obs_te=os.path.join(DR.OUT, 'obs_te.npy'),
               fc_te=os.path.join(DR.OUT, 'fc_te.npy'),
               params=os.path.join(DR.OUT, 'params.npz'),
               pool_dir=POOL_OLD,
               pi=pi.tolist(), pj=pj.tolist(), tri=tri, V=V, V2=V2)

    _init(cfg)
    res = [None] * NDAY
    PROCS = int(os.environ.get('DIAG_SCC_PROCS', '0')) or max(1, min(10, (os.cpu_count() or 4) - 3))
    _log('processes: %d' % PROCS)
    chunks = [np.arange(t, NDAY, PROCS) for t in range(PROCS)]
    if PROCS > 1:
        with mp.get_context('spawn').Pool(PROCS, initializer=_init, initargs=(cfg,)) as pool:
            for i, part in enumerate(pool.imap_unordered(_run_subset, chunks)):
                for t, d in part:
                    res[t] = d
                _log('  block %d of %d done (%.1f min)' % (i + 1, PROCS, (time.time() - t0) / 60))
    else:
        for t, d in _run_subset(chunks[0]):
            res[t] = d

    ARMS = ('SCC', 'SS_old', 'SS_new', 'SS_VPD')

    def arr(nm, key):
        return np.array([res[t][nm][key] for t in range(NDAY)], np.float64)

    v = {a: arr(a, 'var1') for a in ARMS}
    rd = {a: arr(a, 'rd') for a in ARMS}
    v2 = {a: arr(a, 'vs2') for a in ARMS}
    v5 = {a: arr(a, 'vs5') for a in ARMS}
    fa = {a: arr(a, 'fair') for a in ARMS}
    v_obs = arr('obs', 'var1')
    wet = np.array([res[t]['diag']['wet'] for t in range(NDAY)])
    k0med = np.array([res[t]['diag']['k0_med'] for t in range(NDAY)])
    m0med = np.array([res[t]['diag']['m0_med'] for t in range(NDAY)])
    neff = np.array([res[t]['diag']['n_eff_mean'] for t in range(NDAY)])
    nflip = np.array([res[t]['diag']['n_flip_frac'] for t in range(NDAY)])
    nchg = np.array([res[t]['diag']['n_chg_frac'] for t in range(NDAY)])

    chk = dict(ss_old_var1=float(np.nanmean(v['SS_old'])),
               scc_var1=float(np.nanmean(v['SCC'])),
               d_ss_old=abs(float(np.nanmean(v['SS_old'])) - ANCHOR['SS_old_var1']),
               d_scc=abs(float(np.nanmean(v['SCC'])) - ANCHOR['SCC_var1']))
    chk['pass'] = bool(chk['d_ss_old'] < 1e-3 and chk['d_scc'] < 1e-3)

    m = lambda x: float(np.nanmean(x))
    pooled = {a: dict(var1=m(v[a]), rd=m(rd[a]), vs5=m(v5[a]), vs2=m(v2[a]),
                      fair=m(fa[a])) for a in ARMS}
    pooled['obs'] = dict(var1=m(v_obs))

    q = np.percentile(wet, [25, 50, 75])
    layers = {}
    for nm, msk in (('driest 25 pct', wet <= q[0]), ('second 25 pct', (wet > q[0]) & (wet <= q[1])),
                    ('third 25 pct', (wet > q[1]) & (wet <= q[2])), ('wettest 25 pct', wet > q[2])):
        layers[nm] = dict(n=int(msk.sum()), obs=m(v_obs[msk]),
                          **{a: m(v[a][msk]) for a in ARMS},
                          new=m(v['SS_new'][msk]), vpd=m(v['SS_VPD'][msk]),
                          ratio_new=m(v['SS_new'][msk]) / max(m(v_obs[msk]), 1e-12),
                          ratio_vpd=m(v['SS_VPD'][msk]) / max(m(v_obs[msk]), 1e-12),
                          rd_new=m(rd['SS_new'][msk]), rd_vpd=m(rd['SS_VPD'][msk]),
                          vs2_new=m(v2['SS_new'][msk]), vs2_vpd=m(v2['SS_VPD'][msk]))

    out = dict(meta=dict(n_day=NDAY, nmem=NMEM, n_pairs=int(pi.size), n_vpair=int(V['q']),
                         pool_old=POOL_OLD, pool_new=POOL_NEW,
                         minutes=(time.time() - t0) / 60.0),
               anchor=chk, pooled=pooled, layers=layers,
               diag=dict(k0_med=m(k0med), m0_med=m(m0med),
                         n_eff_mean=m(neff), n_flip_frac=m(nflip), n_chg_frac=m(nchg),
                         neff_over_nmem=m(neff) / NMEM,
                         flip_days=int((nflip > 0).sum())))

    with open(os.path.join(config.WORK_DIR, 'orderings.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    np.savez(os.path.join(config.WORK_DIR, 'orderings.npz'),
             **{'var1_' + a: v[a] for a in ARMS},
             **{'rd_' + a: rd[a] for a in ARMS},
             **{'vs2_' + a: v2[a] for a in ARMS},
             **{'vs5_' + a: v5[a] for a in ARMS},
             **{'fair_' + a: fa[a] for a in ARMS},
             var1_obs=v_obs, wet=wet, k0_med=k0med, m0_med=m0med,
             n_eff=neff, n_flip=nflip, n_chg=nchg)

    _log('')
    _log('===== anchor check =====')
    _log('  shuffled VAR1  reproduced %.5f  expected %.5f  diff %.2e'
         % (chk['ss_old_var1'], ANCHOR['SS_old_var1'], chk['d_ss_old']))
    _log('  calibrated VAR1 reproduced %.5f  expected %.5f  diff %.2e'
         % (chk['scc_var1'], ANCHOR['SCC_var1'], chk['d_scc']))
    _log('  result: %s' % ('passed' if chk['pass'] else 'FAILED'))
    _log('')
    _log('===== pooled scores =====')
    _log('%-8s %10s %10s %10s %10s %8s' % ('metric', 'calib', 'rnd', 'rnd_new', 'vpd', 'vpd-rnd'))
    for key, lab in (('var1', 'VAR1'), ('rd', 'RD'), ('vs5', 'VS p=0.5'), ('vs2', 'VS p=2')):
        r = [pooled[a][key] for a in ARMS]
        _log('%-8s %10.4f %10.4f %10.4f %10.4f %8.3f'
             % (lab, r[0], r[1], r[2], r[3], r[2] - r[3]))
    _log('%-8s %10.4f %10.4f %10.4f %10.4f %8s'
         % ('fair', *(pooled[a]['fair'] for a in ARMS), '-'))
    _log('%-8s %10.4f' % ('obs VAR1', m(v_obs)))
    _log('')
    _log('VAR1 relative to the observation: random %.1fx, VPD %.1fx'
         % (m(v['SS_new']) / m(v_obs), m(v['SS_VPD']) / m(v_obs)))
    _log('')
    _log('===== diagnostics before the scores =====')
    _log('  zeros in the template (median) %.1f of 50; zeros in the output %.1f of 50'
         % (m(k0med), m(m0med)))
    _log('  positions where VPD acts, n_eff = %.2f of 50 (%.1f%%)'
         % (m(neff), 100 * m(neff) / NMEM))
    _log('  cells whose order moves %.1f%%; cells whose value changes %.1f%%'
         % (100 * m(nflip), 100 * m(nchg)))
    _log('')
    for nm, d in layers.items():
        _log('[%-6s] n=%3d  obs %6.4f | SCC %7.2f  new %7.2f (%4.0fx)  '
             'vpd %7.2f (%4.0fx) | VS2 %.1f→%.1f'
             % (nm, d['n'], d['obs'], d['SCC'], d['new'], d['ratio_new'],
                d['vpd'], d['ratio_vpd'], d['vs2_new'], d['vs2_vpd']))
    _log('')
    _log('done in %.1f min -> order_members.json' % ((time.time() - t0) / 60))

if __name__ == '__main__':
    main()
