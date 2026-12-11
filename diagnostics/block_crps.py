# -*- coding: utf-8 -*-
"""
Fair CRPS of block averages, kept block by block.

Blocks of 1, 5, 10 and 20 grid cells are formed on the 0.05 degree grid, so
that 20 cells make one degree. The average of a block is scored with the
fair CRPS of Ferro (2014) for every ordering, and each block value is stored
next to the observed block mean. Keeping the blocks rather than the daily
domain mean is what allows the scores to be grouped by rainfall afterwards.
The one-cell block is the anchor: there every ordering gives the same score.
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA          # noqa: E402
import spatial_indices as SA        # noqa: E402
import daily_metrics as D7              # noqa: E402

M = 50
ARMS = ['scc', 'rnd', 'trc', 'vpd']
BLKS = [1, 5, 10, 20]

NDAY = int(os.environ.get('NDAY', 731))
NPROC = int(os.environ.get('NPROC', 10))
STEP = int(os.environ.get('STEP', 1))
OUTJSON = 'block_scores.json'
OUTNPZ = 'block_scores.npz'

DAYS = [i for i in range(0, 731, STEP)][:NDAY]

H, W = IA.H, IA.W
LM = IA.LANDM
LID = IA.LID

BLKINFO = {}
for n in BLKS:
    if n == 1:
        BLKINFO[n] = None
        continue
    ny, nx = H // n, W // n
    lb = LM[:ny * n, :nx * n].reshape(ny, n, nx, n)
    cnt = lb.sum((1, 3)).astype(np.float64)
    ok = cnt >= 0.90 * n * n
    BLKINFO[n] = (ny, nx, cnt, ok)

def blockvals(G, n):
    if n == 1:
        return G.reshape(-1)[LID]
    ny, nx, cnt, ok = BLKINFO[n]
    s = np.where(np.isfinite(G), G, 0.0)[:ny * n, :nx * n].reshape(ny, n, nx, n).sum((1, 3))
    return s[ok] / cnt[ok]

def crps_fair_vec(X, o, chunk=40000):
    X.sort(axis=0)
    m = X.shape[0]
    w = (2.0 * np.arange(1, m + 1) - m - 1.0).reshape(-1, 1)
    B = X.shape[1]
    cr = np.empty(B, np.float64)
    sp = np.empty(B, np.float64)
    er = np.empty(B, np.float64)
    for i in range(0, B, chunk):
        sl = slice(i, min(i + chunk, B))
        xc = np.asarray(X[:, sl], np.float64)
        oc = o[sl]
        mu = xc.mean(axis=0)
        sp[sl] = xc.std(axis=0, ddof=1)
        er[sl] = np.abs(mu - oc)
        a = np.abs(xc - oc[None, :]).mean(axis=0)
        s = (w * xc).sum(axis=0)
        cr[sl] = a - s / (m * (m - 1.0))
    return cr, sp, er

def day_job(t):
    D = IA.gen2(t)
    o = np.asarray(D['o'], np.float64)
    OG = SA.griddify(o)
    y = np.asarray(D['y'], np.float32)
    ys = np.sort(y, axis=0)
    Tt = D['Tt']
    Vp = D['Vp']
    rnd = np.random.default_rng(12345 + t).random(Tt.shape)

    rk = dict(
        rnd=SA.invert(SA.order_key(Tt, rnd, rnd)).astype(np.uint8),
        trc=SA.invert(SA.order_key(Tt, D7.nbsum(Tt, 3), rnd)).astype(np.uint8),
        vpd=SA.invert(SA.order_key(Tt, -Vp, rnd)).astype(np.uint8),
    )
    idx = np.arange(IA.N)

    ob = {n: blockvals(OG, n) for n in BLKS}
    assert np.allclose(ob[1], o), 'C3 blockvals(OG,1) != observed land-point vector'

    rec = {a: {} for a in ARMS}
    blkmap = {'obs%d' % n: ob[n].astype(np.float32) for n in BLKS if n >= 5}

    for a in ARMS:
        X = {n: np.empty((M, ob[n].size), np.float32 if n == 1 else np.float64) for n in BLKS}
        for m in range(M):
            src = y[m] if a == 'scc' else ys[rk[a][m], idx]
            G = SA.griddify(np.asarray(src, np.float64))
            for n in BLKS:
                X[n][m] = blockvals(G, n)
        for n in BLKS:
            c, sp, er = crps_fair_vec(X[n], ob[n])
            rec[a]['crpsb%d' % n] = float(c.mean())
            rec[a]['sprd%d' % n] = float(sp.mean())
            rec[a]['err%d' % n] = float(er.mean())
            if n >= 5:
                blkmap['%s%d' % (a, n)] = c.astype(np.float32)

    c1 = max(abs(rec[a]['crpsb1'] - rec[ARMS[0]]['crpsb1']) for a in ARMS)
    if c1 > 1e-9:
        raise AssertionError('C1 failed: BLK=1 CRPS differs between orderings, max %.3e' % c1)

    return dict(t=int(t), date=IA.date_of(t), arms=rec), blkmap

def main():
    t0 = time.time()
    print('day %d (%s to %s), %d members, orderings %s, blocks %s, %d processes'
          % (len(DAYS), IA.date_of(DAYS[0]), IA.date_of(DAYS[-1]), M,
             '/'.join(ARMS), BLKS, NPROC), flush=True)

    recs = []
    blocks = []          # [(t, blkmap), ...]

    def consume(r):
        rec, blkmap = r
        recs.append(rec)
        blocks.append((rec['t'], blkmap))

    if NPROC <= 1:
        for t in DAYS:
            consume(day_job(t))
            if len(recs) % 5 == 0:
                el = time.time() - t0
                print('  ... %d/%d  %.1f min, about %.1f min to go'
                      % (len(recs), len(DAYS), el / 60, el / 60 * len(DAYS) / len(recs)), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(NPROC, maxtasksperchild=1) as pool:
            for i, r in enumerate(pool.imap_unordered(day_job, DAYS), 1):
                consume(r)
                if i % 25 == 0:
                    el = time.time() - t0
                    print('  ... %d/%d  %.1f min, about %.1f min to go'
                          % (i, len(DAYS), el / 60, el / 60 * len(DAYS) / i), flush=True)

    recs.sort(key=lambda r: r['t'])
    json.dump(dict(days=DAYS, arms=ARMS, blks=BLKS, n_mem=M, n_day=len(recs), recs=recs),
              open(os.path.join(config.WORK_DIR, OUTJSON), 'w', encoding='utf-8'), ensure_ascii=False)

    blocks.sort(key=lambda x: x[0])
    keys = sorted(blocks[0][1])
    out = {k: np.stack([bm[k] for _, bm in blocks]) for k in keys}
    np.savez_compressed(os.path.join(config.WORK_DIR, OUTNPZ), **out)

    print('%d days done in %.1f min' % (len(recs), (time.time() - t0) / 60), flush=True)
    print('  -> %s  (%d keys)' % (OUTNPZ, len(out)), flush=True)

    print('\ndomain means (lower is better)')
    print('block  ' + '  '.join('%-9s' % a for a in ARMS))
    for n in BLKS:
        print('%5d  ' % n + '  '.join('%9.4f' % np.mean([r['arms'][a]['crpsb%d' % n] for r in recs])
                                      for a in ARMS))

if __name__ == '__main__':
    main()
