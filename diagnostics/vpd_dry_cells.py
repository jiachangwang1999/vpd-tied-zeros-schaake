# -*- coding: utf-8 -*-
"""
Are dry days with a low VPD days on which rain fell nearby?

The analysis of vpd_wet_frequency cannot exclude the reverse causation: rain
moistens the air, so a wet day tends to have a low VPD. This analysis keeps
only the days on which the cell itself recorded no rain, so that local
rainfall cannot have lowered the VPD, and asks how often rain fell within
one degree.
"""
import os
import sys
import json
import time
import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import ensemble_data as GX

POOL = config.POOL_DIR
OUT = os.path.join(config.WORK_DIR, 'vpd_dry_neighbors.json')
TMP = os.path.join(config.WORK_DIR, '_tmp_nb')

H, W = GX.H, GX.W
LID = (GX.ai - GX.I0) * W + (GX.aj - GX.J0)

NQ = 10
NB = 20000
WIN = int(os.environ.get('WIN', 21))       # 21 × 0.05° = 1.0°
MONTHS = [int(x) for x in (os.environ.get('MONTHS') or
                           ','.join(str(k) for k in range(1, 13))).split(',')]

def land_to_grid(v):
    g = np.zeros(H * W, np.float32)
    g[LID] = v
    return g.reshape(H, W)

def pass1(p, nt, nl, mm1, mm8):
    cnt = np.zeros(nt, np.int32)
    for t in range(nt):
        rain = np.asarray(p[t], np.float32)
        wet = land_to_grid((rain > 0).astype(np.float32))
        s1 = uniform_filter(wet, size=WIN, mode='constant', cval=0.0) * (WIN * WIN)
        s8 = uniform_filter(wet, size=3, mode='constant', cval=0.0) * 9.0
        b1 = (s1 > 0.5).ravel()[LID]
        b8 = (s8 > 1.5).ravel()[LID]
        d = rain == 0
        mm1[t] = b1
        mm8[t] = b8
        cnt[t] = int(d.sum())
    mm1.flush(); mm8.flush()
    return cnt

def one_month(m):
    t0 = time.time()
    p = np.load(os.path.join(POOL, 'pool_%02d.npy' % m), mmap_mode='r')
    v = np.load(os.path.join(POOL, 'vpdp_%02d.npy' % m), mmap_mode='r')
    nt, nl = p.shape

    if not os.path.isdir(TMP):
        os.makedirs(TMP)
    mm1 = np.lib.format.open_memmap(os.path.join(TMP, 'nb1_%02d.npy' % m),
                                    mode='w+', dtype=bool, shape=(nt, nl))
    mm8 = np.lib.format.open_memmap(os.path.join(TMP, 'nb8_%02d.npy' % m),
                                    mode='w+', dtype=bool, shape=(nt, nl))
    cnt = pass1(p, nt, nl, mm1, mm8)
    t1 = time.time()

    a1 = np.zeros((NQ, nl), np.float32)
    a8 = np.zeros((NQ, nl), np.float32)
    av = np.zeros((NQ, nl), np.float32)
    nk = np.zeros((NQ, nl), np.int32)
    for c0 in range(0, nl, NB):
        c1 = min(c0 + NB, nl)
        vb = np.asarray(v[:, c0:c1], dtype=np.float32)
        rb = np.asarray(p[:, c0:c1], dtype=np.float32)
        dry = rb == 0
        vv = np.where(dry, vb, np.inf)
        idx = np.argsort(vv, axis=0, kind='stable')
        rk = np.empty(idx.shape, np.int32)
        np.put_along_axis(rk, idx, np.broadcast_to(
            np.arange(nt, dtype=np.int32)[:, None], idx.shape).copy(), axis=0)
        nd = np.maximum(dry.sum(axis=0) - 1, 1)
        rn = rk / nd[None, :]
        bq = np.clip((rn * NQ).astype(np.int8), 0, NQ - 1)
        b1 = np.asarray(mm1[:, c0:c1])
        b8 = np.asarray(mm8[:, c0:c1])
        for k in range(NQ):
            sel = dry & (bq == k)
            nk[k, c0:c1] = sel.sum(axis=0)
            a1[k, c0:c1] = (b1 & sel).sum(axis=0)
            a8[k, c0:c1] = (b8 & sel).sum(axis=0)
            av[k, c0:c1] = np.where(sel, vv, 0).sum(axis=0)
    b1 = b8 = None
    del mm1, mm8
    import gc
    gc.collect()
    for f in ('nb1_%02d.npy' % m, 'nb8_%02d.npy' % m):
        try:
            os.remove(os.path.join(TMP, f))
        except PermissionError:
            pass

    tot = nk.sum(axis=1).astype(np.float64)
    p1 = a1.sum(axis=1) / np.maximum(tot, 1)
    p8 = a8.sum(axis=1) / np.maximum(tot, 1)
    vm = av.sum(axis=1) / np.maximum(tot, 1)
    print('[month %02d] nday=%d dry=%d  conv %.1fs + bins %.1fs'
          % (m, nt, int(cnt.sum()), t1 - t0, time.time() - t1), flush=True)
    return dict(nday=int(nt), n_dry=int(cnt.sum()), win=WIN,
                nk=tot.astype(int).tolist(), vpd=vm.tolist(),
                p_nb1=p1.tolist(), p_nb8=p8.tolist())

def main():
    out = dict(months={}, meta=dict(pool=POOL, nq=NQ, win=WIN,
                                    note='dry days only; per-cell VPD deciles within month'))
    for m in MONTHS:
        out['months'][str(m)] = one_month(m)
        with open(OUT, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)

    Wt = np.array([out['months'][str(m)]['nk'] for m in MONTHS], np.float64)
    A1 = np.array([np.array(out['months'][str(m)]['p_nb1']) *
                   np.array(out['months'][str(m)]['nk']) for m in MONTHS])
    A8 = np.array([np.array(out['months'][str(m)]['p_nb8']) *
                   np.array(out['months'][str(m)]['nk']) for m in MONTHS])
    V = np.array([out['months'][str(m)]['vpd'] for m in MONTHS])
    P1 = A1.sum(0) / np.maximum(Wt.sum(0), 1)
    P8 = A8.sum(0) / np.maximum(Wt.sum(0), 1)
    Vm = V.mean(0)
    print('\n=== summary over dry days (%d months) ===' % len(MONTHS))
    print('%4s %10s %12s %12s %12s' % ('dec', 'VPD(kPa)', 'P(rain in 1 deg)', 'P(rain in 8 nbr)', 'share'))
    for k in range(NQ):
        print('%4d %9.3f %11.4f %11.4f %11.1f%%'
              % (k + 1, Vm[k], P1[k], P8[k], 100 * Wt.sum(0)[k] / Wt.sum()))
    print('\n1 deg: %.4f -> %.4f (%+.1f%%)   |  8 nbr: %.4f -> %.4f (%+.1f%%)'
          % (P1[0], P1[-1], 100 * (P1[-1] / P1[0] - 1),
             P8[0], P8[-1], 100 * (P8[-1] / P8[0] - 1)))
    out['summary'] = dict(months=MONTHS, vpd=Vm.tolist(),
                          p_nb1=P1.tolist(), p_nb8=P8.tolist())
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('\n-> %s' % OUT)

if __name__ == '__main__':
    main()
