# -*- coding: utf-8 -*-
"""
Generate calibrated ensembles day by day and score them.

Reads the fitted parameters, the archived forecasts and the observations of
the test period, draws M members for each test day from the conditional
distribution, and scores them with calibration_metrics. Each day uses its
own random seed (1234 + t), so the run is reproducible and can be split
over processes.

Called from seasonal_calibration.py once the fit is finished; it has no
entry point of its own.
"""
import os, sys, json, time, gc, datetime as dt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

_EV = {}

def _eval_init(cfg):
    global _EV
    import seasonal_calibration as F
    _EV['cfg'] = cfg
    for kk in ('M', 'NMEM', 'NDAY', 'SS'):
        _EV[kk] = cfg[kk]
    _EV['obs_te'] = np.load(cfg['obs_te'], mmap_mode='r')
    _EV['fc_te'] = np.load(cfg['fc_te'], mmap_mode='r')
    z = np.load(cfg['params'])
    par = z['par']; muo = z['muo']; sdo = z['sdo']
    a_, b_, c_, d_, r_ = par[:, 0], par[:, 1], par[:, 2], par[:, 3], par[:, 4]
    _EV['muo'] = muo.astype(np.float64); _EV['sdo'] = sdo.astype(np.float64)
    _EV['mf'] = a_[None, :] + b_[None, :] * muo
    _EV['sf'] = np.maximum(c_[None, :] + d_[None, :] * sdo, 1e-6)
    _EV['rho'] = np.clip(r_, 0.0, 0.9999)
    _EV['lam_o'] = float(z['lam_o']); _EV['lam_f'] = float(z['lam_f'])
    _EV['mon_te'] = F.month_of_days(F.TE0, cfg['NDAY'])
    _EV['pool_dir'] = cfg['pool_dir']; _EV['pool'] = {}
    _EV['pi'] = (np.asarray(cfg['pi'], np.int64) if cfg['pi'] is not None else None)
    _EV['pj'] = (np.asarray(cfg['pj'], np.int64) if cfg['pj'] is not None else None)

def _pool(k):
    p = _EV['pool'].get(k)
    if p is None:
        p = np.load(os.path.join(_EV['pool_dir'], 'pool_%02d.npy' % k), mmap_mode='r')
        _EV['pool'][k] = p
    return p

def _eval_day(t):
    import numpy as np
    from scipy.special import ndtr, ndtri
    import seasonal_calibration as F
    EV = _EV
    M = EV['M']; NMEM = EV['NMEM']
    wc_f = float(F.Z_FC) ** EV['lam_f']
    rng = np.random.default_rng(1234 + t)
    k = int(EV['mon_te'][t]); kk = k - 1
    o = np.asarray(EV['obs_te'][t], np.float64)
    n10o = float(np.count_nonzero(o > 10.0)); mxo = float(o.max())
    pi, pj = EV['pi'], EV['pj']
    wj = (2.0 * np.arange(1, NMEM + 1) - NMEM - 1).astype(np.float64)
    den_w = float(NMEM * (NMEM - 1))
    out = {}
    out['__var1_obs__'] = (float(((o[pi] - o[pj]) ** 2).mean())
                           if (pi is not None and pi.size) else float('nan'))

    def _acc(nm, yy, ysort):
        e1 = np.abs(yy - o[None, :]).mean(0)
        e2 = 2.0 * (wj @ ysort) / den_w
        rm = yy.mean(0)
        v1 = (float(((yy[:, pi] - yy[:, pj]) ** 2).mean())
              if (pi is not None and pi.size) else np.nan)
        return dict(e1=float(e1.mean()), e2=float(e2.mean()),
                    mae=float(np.abs(rm - o).mean()),
                    tot_n=float(rm.sum()), tot_d=float(o.sum()),
                    a10_n=float(np.count_nonzero(rm > 10.0)), a10_d=n10o,
                    mr=float(rm.max()), mr_o=mxo,
                    fair=float(e1.mean() - 0.5 * e2.mean()), var1=v1)

    f = F.pw_fwd(np.asarray(EV['fc_te'][t], np.float64), EV['lam_f'])
    mf = EV['mf'][kk]; sf = EV['sf'][kk]; rr = EV['rho']
    mo_t = EV['muo'][kk]; so_t = EV['sdo'][kk]
    np.minimum(f, mf + sf * ndtri(F.PEXT), out=f)
    low = f <= wc_f
    if low.any():
        u = rng.random(int(low.sum())) * np.maximum(ndtr((wc_f - mf[low]) / sf[low]), 1e-12)
        f[low] = mf[low] + sf[low] * ndtri(np.maximum(u, 1e-12))
    mu_c = mo_t + rr * (so_t / sf) * (f - mf)
    sd_c = so_t * np.sqrt(np.maximum(1.0 - rr ** 2, 0.0))
    y = F.pw_inv(mu_c[None, :] + sd_c[None, :] * rng.normal(size=(NMEM, M)), EV['lam_o'])
    np.maximum(y, 0.0, out=y)
    ys = np.sort(y, axis=0)
    out['SCC'] = _acc('SCC', y, ys)
    if EV['SS']:
        P = _pool(k)
        oi = rng.choice(P.shape[0], size=NMEM, replace=False)
        Tt = np.asarray(P[oi], np.float64)
        Tt += rng.random((NMEM, M)) * 1e-6
        order = np.argsort(Tt, axis=0, kind='stable')
        ysh = np.empty_like(y)
        np.put_along_axis(ysh, order, ys, axis=0)
        out['SCC_SS'] = _acc('SCC_SS', ysh, ys)
        del oi, Tt, order, ysh
    del y, ys, f, mu_c, sd_c
    return t, out

def run_eval(OUTDIR, sel, la, lo, par, muo, sdo, lam_o, lam_f,
             NDAY=731, SS=True, NMEM=50, log=print):
    import multiprocessing as mp
    import seasonal_calibration as F
    from seasonal_calibration import read_cols, month_of_days, OBS_NC, CTRL_NC, TE0, CTRL_T0_NC, OBS_TEND
    M = sel.size
    t0 = time.time()
    log('evaluation on %d processes: M=%d NDAY=%d NMEM=%d SS=%s' % (PROCS, M, NDAY, NMEM, SS))

    obs_te_fn = os.path.join(OUTDIR, 'obs_te.npy')
    fc_te_fn = os.path.join(OUTDIR, 'fc_te.npy')
    if not (os.path.exists(obs_te_fn) and os.path.exists(fc_te_fn)):
        np.save(obs_te_fn, read_cols(OBS_NC, 'rainfall', TE0, TE0 + NDAY, sel))
        np.save(fc_te_fn, read_cols(CTRL_NC, 'ecmwf_tp', TE0 - CTRL_T0_NC,
                                    TE0 - CTRL_T0_NC + NDAY, sel))
    log('test-period data ready after %.1f min' % ((time.time() - t0) / 60))

    pool_dir = os.path.join(OUTDIR, 'pool')
    need_p = [os.path.join(pool_dir, 'pool_%02d.npy' % k) for k in range(1, 13)]
    if SS and not all(os.path.exists(p) for p in need_p):
        os.makedirs(pool_dir, exist_ok=True)
        m_ok = month_of_days(0, OBS_TEND)
        rows = {k: np.nonzero(m_ok == k)[0] for k in range(1, 13)}
        pools = {k: np.empty((rows[k].size, M), np.float32) for k in range(1, 13)}
        for j in range(F.NBLK):
            a = np.asarray(np.load(os.path.join(F.BLKDIR, 'obs_b%03d.npy' % j),
                                   mmap_mode='r'))
            off = _edges_off(j)
            for k in range(1, 13):
                pools[k][:, off[0]:off[1]] = a[rows[k], :]
            del a
        for k in range(1, 13):
            np.save(os.path.join(pool_dir, 'pool_%02d.npy' % k), pools[k])
        log('template pool ready after %.1f min' % ((time.time() - t0) / 60))

    ai = np.rint((la[sel] + 90) / 0.05).astype(np.int64)
    aj = np.rint((lo[sel] + 180) / 0.05).astype(np.int64)
    key = {}
    for i in range(M):
        key[(int(ai[i]), int(aj[i]))] = i
    pairs = []
    for i in range(M):
        for kk in ((int(ai[i]), int(aj[i]) + 1), (int(ai[i]) + 1, int(aj[i]))):
            j = key.get(kk)
            if j is not None:
                pairs.append((i, j))
    pairs = np.array(pairs, np.int64) if pairs else np.zeros((0, 2), np.int64)
    if pairs.shape[0] > 20000:
        rp = np.random.default_rng(99)
        pairs = pairs[np.sort(rp.choice(pairs.shape[0], 20000, replace=False))]
    log('adjacent pairs: %d' % pairs.shape[0])

    cfg = dict(M=int(M), NDAY=int(NDAY), NMEM=int(NMEM), SS=bool(SS),
               obs_te=obs_te_fn, fc_te=fc_te_fn, params=os.path.join(OUTDIR, 'params.npz'),
               pool_dir=pool_dir, sel=[int(v) for v in sel],
               pi=(pairs[:, 0].tolist() if pairs.size else None),
               pj=(pairs[:, 1].tolist() if pairs.size else None))

    PROCS = int(os.environ.get('SCC_EVAL_PROCS', '0')) or max(1, min(10, (os.cpu_count() or 4) - 3))
    log('processes: %d' % PROCS)
    t1 = time.time()
    accs = {}
    perday, var1 = {}, {}
    if PROCS > 1:
        with mp.Pool(PROCS, initializer=_eval_init, initargs=(cfg,)) as pool:
            for i, (t, outd) in enumerate(pool.imap_unordered(_eval_day, range(NDAY), chunksize=4)):
                _merge(accs, perday, var1, NDAY, t, outd)
                if (i + 1) % 100 == 0:
                    log('   %d/%d (%.1f min)' % (i + 1, NDAY, (time.time() - t1) / 60))
    else:
        _eval_init(cfg)
        for t in range(NDAY):
            _, outd = _eval_day(t)
            _merge(accs, perday, var1, NDAY, t, outd)
    log('evaluation done in %.1f min' % ((time.time() - t1) / 60))

    NAMES = ['SCC'] + (['SCC_SS'] if SS else [])
    res = {}
    n = float(NDAY)
    for nm in NAMES:
        A = accs[nm]
        res[nm] = dict(fair=A['e1'] / n - 0.5 * A['e2'] / n, e1=A['e1'] / n, e2=A['e2'] / n,
                       mae=A['mae'] / n, tot=A['tot_n'] / max(A['tot_d'], 1e-12),
                       a10=A['a10_n'] / max(A['a10_d'], 1e-12),
                       maxR=(A['mr'] / n) / max(A['mr_o'] / n, 1e-12),
                       var1=float(np.nanmean(var1[nm])))
    var1_obs = float(np.nanmean(var1['__obs__']))
    out = dict(meta=dict(mesh=('full' if M > 100000 else 'pilot'), M=int(M),
                         n_day=NDAY, NMEM=NMEM, SS=SS, lam_o=float(lam_o), lam_f=float(lam_f),
                         z_obs=F.Z_OBS, z_fc=F.Z_FC, pext=float(F.PEXT),
                         var1_obs=var1_obs, n_pairs=int(pairs.shape[0]),
                         minutes=(time.time() - t0) / 60.0,
                         ts=time.strftime('%Y-%m-%d %H:%M:%S')),
               results=res)
    with open(os.path.join(OUTDIR, 'eval_results.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    np.savez(os.path.join(OUTDIR, 'perday.npz'),
             **{'%s_fair' % nm: perday[nm] for nm in NAMES},
             **{'%s_var1' % nm: var1[nm] for nm in NAMES},
             var1_obs=var1['__obs__'])
    log('')
    log('============ calibration, %s, %d points x %d days ============' %
        ('full' if M > 100000 else 'pilot', M, NDAY))
    log('%-11s %9s %9s %8s %8s %8s %9s' % ('arm', 'fair', 'MAE', 'tot', 'A10', 'maxR', 'VAR1'))
    for nm in NAMES:
        r = res[nm]
        log('%-11s %9.5f %9.5f %8.5f %8.4f %8.4f %9.4f'
            % (nm, r['fair'], r['mae'], r['tot'], r['a10'], r['maxR'], r['var1']))
    log('%-11s %9s %9s %8s %8s %8s %9.4f' % ('obs', '-', '-', '-', '-', '-', var1_obs))
    log('total %.1f min' % ((time.time() - t0) / 60))
    return out

_EDGES_CACHE = {}

def _edges_off(j):
    import seasonal_calibration as F
    if not _EDGES_CACHE:
        e = json.load(open(os.path.join(F.BLKDIR, '_meta.json'), encoding='utf-8'))['edges']
        _EDGES_CACHE['e'] = np.asarray(e, np.int64)
    e = _EDGES_CACHE['e']
    return int(e[j]), int(e[j + 1])

def _merge(accs, perday, var1, NDAY, t, outd):
    for nm, d in outd.items():
        if nm.startswith('__'):
            continue
        A = accs.setdefault(nm, dict(e1=0.0, e2=0.0, mae=0.0, tot_n=0.0, tot_d=0.0,
                                     a10_n=0.0, a10_d=0.0, mr=0.0, mr_o=0.0))
        A['e1'] += d['e1']; A['e2'] += d['e2']; A['mae'] += d['mae']
        A['tot_n'] += d['tot_n']; A['tot_d'] += d['tot_d']
        A['a10_n'] += d['a10_n']; A['a10_d'] += d['a10_d']
        A['mr'] += d['mr']; A['mr_o'] += d['mr_o']
        if nm not in perday:
            perday[nm] = np.full(NDAY, np.nan); var1[nm] = np.full(NDAY, np.nan)
        perday[nm][t] = d['fair']
        var1[nm][t] = d['var1']
    if '__obs__' not in var1:
        var1['__obs__'] = np.full(NDAY, np.nan)
    var1['__obs__'][t] = outd.get('__var1_obs__', np.nan)
