# -*- coding: utf-8 -*-
"""
Rain frequency against the VPD percentile of a cell.

For each cell and month, the days of the template period are sorted into ten
percentiles of the cell's own VPD, and the frequency of rain (rainfall > 0)
is counted in each percentile. Sorting within the cell removes the spatial
contrast between dry inland and moist coastal climates.

Usage: MONTHS=6 python vpd_wet_frequency.py    (default: all twelve months)
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

POOL = config.POOL_DIR
OUT = os.path.join(config.WORK_DIR, 'vpd_wet_frequency.json')

NQ = 10
NB = 20000
THR = 0.0

MONTHS = [int(x) for x in (os.environ.get('MONTHS') or
                           ','.join(str(k) for k in range(1, 13))).split(',')]

def one_month(m):
    t0 = time.time()
    p = np.load(os.path.join(POOL, 'pool_%02d.npy' % m), mmap_mode='r')
    v = np.load(os.path.join(POOL, 'vpdp_%02d.npy' % m), mmap_mode='r')
    n, nl = p.shape
    edges = [(k * n) // NQ for k in range(NQ)] + [n]

    wet_f = np.zeros((NQ, nl), np.float32)
    vpd_m = np.zeros((NQ, nl), np.float32)
    for c0 in range(0, nl, NB):
        c1 = min(c0 + NB, nl)
        vv = np.asarray(v[:, c0:c1], dtype=np.float32)
        ww = np.asarray(p[:, c0:c1]) > THR
        idx = np.argsort(vv, axis=0, kind='stable')
        ws = np.take_along_axis(ww, idx, axis=0)
        vs = np.take_along_axis(vv, idx, axis=0)
        for k in range(NQ):
            s = slice(edges[k], edges[k + 1])
            wet_f[k, c0:c1] = ws[s].mean(axis=0)
            vpd_m[k, c0:c1] = vs[s].mean(axis=0)
    print('[month %02d] n=%d nland=%d  %.1f s' % (m, n, nl, time.time() - t0), flush=True)
    return dict(nday=int(n), nland=int(nl),
                wet=wet_f.mean(axis=1).tolist(),
                vpd=vpd_m.mean(axis=1).tolist(),
                wet_q25=np.percentile(wet_f, 25, axis=1).tolist(),
                wet_q75=np.percentile(wet_f, 75, axis=1).tolist())

def main():
    out = dict(months={}, meta=dict(pool=POOL, nq=NQ, thr=THR, key='in-cell VPD deciles'))
    for m in MONTHS:
        out['months'][str(m)] = one_month(m)
        with open(OUT, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)

    W = np.array([out['months'][str(m)]['wet'] for m in MONTHS])
    V = np.array([out['months'][str(m)]['vpd'] for m in MONTHS])
    mean_w = W.mean(axis=0)
    print('\n=== summary (equal weight over %d months) ===' % len(MONTHS))
    print('%4s %10s %10s %10s' % ('dec', 'P(wet)', 'VPD(kPa)', 'vs dec1'))
    for k in range(NQ):
        print('%4d %9.4f %10.3f %+9.4f' % (k + 1, mean_w[k], V.mean(axis=0)[k],
                                           mean_w[k] - mean_w[0]))
    print('\ntop decile against bottom decile: %.4f -> %.4f (%+.4f, %+.1f pct)'
          % (mean_w[0], mean_w[-1], mean_w[-1] - mean_w[0],
             100 * (mean_w[-1] / mean_w[0] - 1)))
    out['summary'] = dict(months=MONTHS, wet=mean_w.tolist(),
                          vpd=V.mean(axis=0).tolist())
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('\n-> %s' % OUT)

if __name__ == '__main__':
    main()
