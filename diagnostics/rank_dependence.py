# -*- coding: utf-8 -*-
"""
RD and VS computed with the definitions used by Zhao et al. (2023).

TRI is the terrain ruggedness index applied to rainfall, RD the normalized
difference of TRI between forecast and observation, and VS the variogram
score of Scheuerer and Hamill (2015). The published variogram score pairs
the m-th ordered member of two cells, which is identical under every
ordering of the tied zeros; the script therefore also computes a variant
that pairs members by identity, and reports both.
"""
import os, sys, json, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA
import spatial_indices as SA

M = 50
H, W = IA.H, IA.W
LM = IA.LANDM

NDAY = int(os.environ.get('NDAY', 731))
STEP = int(os.environ.get('STEP', 1))
NM_USE = int(os.environ.get('NM_USE', 25))
DAYS = [5 + STEP * i for i in range(NDAY) if 5 + STEP * i < 731]
MEM = list(range(0, M, M // NM_USE))[:NM_USE]
ARMS = ('scc', 'fix', 'rnd', 'vpd', 'nbr')
KVS = int(os.environ.get('KVS', 400))

OFF8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

BLK = 40
BI = (np.arange(H) // BLK)[:, None]
BJ = (np.arange(W) // BLK)[None, :]
NBJ = int(W // BLK) + 1
BID = (BI * NBJ + BJ)
B_OF_LAND = BID.ravel()[IA.LID]
NBLK = int(BID.max()) + 1
BLK_CNT = np.bincount(B_OF_LAND, minlength=NBLK).astype(np.float64)
BLK_OK = BLK_CNT >= 350

def sh(A, di, dj, fill=np.nan):
    out = np.full(A.shape, fill, dtype=A.dtype)
    out[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = \
        A[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return out

def fixed_masks():
    cnt = np.zeros((H, W), np.int16)
    for di, dj in OFF8:
        cnt += sh(LM, di, dj, 0).astype(np.int16)
    m8 = (cnt == 8)
    return m8, np.flatnonzero(m8.ravel())

def tri_field(G):
    s2 = np.zeros((H, W), np.float64)
    for di, dj in OFF8:
        d = np.where(np.isfinite(sh(G, di, dj)), G - sh(G, di, dj), 0.0)
        s2 += d * d
    return np.sqrt(s2)

def main():
    t0 = time.time()
    M8, IDX8 = fixed_masks()
    G2L = np.full(H * W, -1, np.int32)
    G2L[IA.LID] = np.arange(IA.N, dtype=np.int32)
    n8 = int(M8.sum())
    print('grid %dx%d, land points with all 8 neighbors %d; days %d, members %d; VS samples %d cells (%d pairs)'
          % (H, W, n8, len(DAYS), len(MEM), KVS, KVS * KVS), flush=True)

    rec = {a: [] for a in ARMS}
    tri_o_all = []
    vs_ord_check = []
    SP = {a: np.zeros(NBLK) for a in ARMS}
    ER2 = {a: np.zeros(NBLK) for a in ARMS}
    OBM = np.zeros(NBLK)
    nd = 0

    for t in DAYS:
        D = IA.gen2(t)
        o = np.asarray(D['o'], np.float64)
        yraw = np.asarray(D['y'], np.float32)
        ys = np.sort(yraw, axis=0)
        Tt = D['Tt']; Vp = D['Vp']
        rnd = np.random.default_rng(12345 + t).random(Tt.shape)

        rk = {}
        rk['rnd'] = SA.invert(SA.order_key(Tt, rnd, rnd))
        rk['vpd'] = SA.invert(SA.order_key(Tt, -Vp, rnd))
        rk['nbr'] = SA.invert(SA.order_key(Tt, SA.nb_key(Tt, 5), rnd))
        rss = (Tt == 0.0).sum(0)
        ordz = np.argsort(np.where(Tt == 0.0, 0.0, 1e30), axis=0, kind='stable')
        rk_fix = SA.invert(D['order_v'])
        vals = np.where(np.arange(M)[:, None] < rss[None, :],
                        np.arange(M)[:, None],
                        np.take_along_axis(rk_fix, ordz, axis=0)).astype(np.int16)
        np.put_along_axis(rk_fix, ordz, vals, axis=0)
        rk['fix'] = rk_fix
        del ordz, vals

        OG = SA.griddify(o)
        tri_o = float(np.mean(tri_field(OG)[M8]))
        tri_o_all.append(tri_o)

        prng = np.random.default_rng(90210 + t)
        sel = prng.choice(IDX8, size=min(KVS, n8), replace=False)
        selL = G2L[sel]
        yo = o[selL].astype(np.float64)
        Do = np.abs(yo[:, None] - yo[None, :]) ** 0.5

        Ys = ys[:, selL].T
        lst = []
        for r in range(len(MEM)):
            v = Ys[:, r].astype(np.float64)
            lst.append(np.abs(v[:, None] - v[None, :]) ** 0.5)
        Dm_ord = np.mean(lst, axis=0)
        vs_ord = float(np.mean((Do - Dm_ord) ** 2))
        vs_ord_check.append(vs_ord)

        ob = np.bincount(B_OF_LAND, weights=o, minlength=NBLK) / BLK_CNT
        OBM += ob
        nd += 1
        for arm in ARMS:
            tri_f = 0.0
            dm = np.zeros_like(Do)
            BM = np.empty((len(MEM), NBLK))
            for i, m in enumerate(MEM):
                Y = yraw[m] if arm == 'scc' else ys[rk[arm][m], np.arange(IA.N)]
                G = SA.griddify(Y)
                tri_f += float(np.mean(tri_field(G)[M8]))
                v = G.ravel()[sel].astype(np.float64)
                dm += np.abs(v[:, None] - v[None, :]) ** 0.5
                BM[i] = np.bincount(B_OF_LAND, weights=Y, minlength=NBLK) / BLK_CNT
            tri_f /= len(MEM)
            dm /= len(MEM)
            SP[arm] += BM.std(0)
            ER2[arm] += (ob - BM.mean(0)) ** 2
            rd = (tri_f - tri_o) / (tri_f + tri_o)
            vs_id = float(np.mean((Do - dm) ** 2))
            rec[arm].append(dict(t=t, tri_f=tri_f, tri_o=tri_o, RD=float(rd),
                                 VS_id=vs_id, VS_ord=vs_ord))
        print('t=%3d  TRIo %7.3f | ' % (t, tri_o) +
              '  '.join('%s TRI %7.2f RD %+.4f VSid %.5f' % (a, rec[a][-1]['tri_f'],
                                                             rec[a][-1]['RD'], rec[a][-1]['VS_id'])
                        for a in ARMS), flush=True)
        print('      (published VS=%.6f, identical for every ordering)' % vs_ord, flush=True)

    summ = {}
    print('\n================ summary over the days (mean +/- 1 s.e.) ================')
    print('%-5s %10s %10s %12s %12s' % ('arm', 'TRI_f', 'RD', 'VS(published)', 'VS_id'))
    for a in ARMS:
        R = rec[a]
        rd = np.array([x['RD'] for x in R]); vs = np.array([x['VS_id'] for x in R])
        tri = np.array([x['tri_f'] for x in R])
        summ[a] = dict(tri_f=float(tri.mean()), tri_se=float(tri.std(ddof=1) / np.sqrt(len(tri))),
                       RD=float(rd.mean()), RD_se=float(rd.std(ddof=1) / np.sqrt(len(rd))),
                       VS=float(np.mean([x['VS_ord'] for x in R])),
                       VS_id=float(vs.mean()), VS_id_se=float(vs.std(ddof=1) / np.sqrt(len(vs))),
                       RD_days=[float(v) for v in rd], VS_id_days=[float(v) for v in vs])
        print('%-5s %10.3f %+10.4f %12.6f %12.5f' % (a, summ[a]['tri_f'], summ[a]['RD'],
                                                     summ[a]['VS'], summ[a]['VS_id']))
    print('%-5s %10.3f' % ('OBS', float(np.mean(tri_o_all))))

    print('\npaired difference against VPD by day (positive is better for VPD)')
    for a in ('scc', 'fix', 'rnd', 'nbr'):
        for key, sign, lab in (('RD', -1.0, 'RD'), ('VS_id', -1.0, 'VS_id')):
            d = sign * (np.array([x[key] for x in rec['vpd']]) - np.array([x[key] for x in rec[a]]))
            m = d.mean(); s = d.std(ddof=1) / np.sqrt(len(d))
            print('  %-4s %-6s %+9.5f ± %.5f   (%+.1fσ)' % (a, lab, m, s, m / s if s else 0))

    print('\ncheck on the published VS: identical for every ordering each day?',
          'max−min across arms = %.2e' %
          max(abs(rec[x][i]['VS_ord'] - rec['vpd'][i]['VS_ord'])
              for x in ARMS for i in range(len(DAYS))))

    print('\n================ sub-regions: ensemble spread against error of the mean ================')
    print('blocks of %dx%d cells (2.2 deg), %d in all; spread = sd across members, error = mean - obs'
          % (BLK, BLK, int(BLK_OK.sum())))
    print('%-5s %10s %10s %9s %9s' % ('arm', 'spread', 'RMSE', 'ratio', 'correlation'))
    blk = {}
    for a in ARMS:
        sp = SP[a] / nd
        rm = np.sqrt(ER2[a] / nd)
        ra = sp[BLK_OK] / rm[BLK_OK]
        cc = float(np.corrcoef(sp[BLK_OK], rm[BLK_OK])[0, 1])
        blk[a] = dict(spread=float(sp[BLK_OK].mean()), rmse=float(rm[BLK_OK].mean()),
                      ratio=float(np.median(ra)), ratio_mean=float(ra.mean()), corr=cc)
        print('%-5s %10.4f %10.4f %9.3f %9.3f' % (a, blk[a]['spread'], blk[a]['rmse'],
                                                  blk[a]['ratio'], cc))
    print('(ratio 1.00 = spread matches error; <1 under-dispersed, >1 over-dispersed)')

    json.dump(dict(days=DAYS, members=MEM, n8=n8, kvs=KVS, summary=summ,
                   tri_obs=float(np.mean(tri_o_all)), block=blk, nblk=int(BLK_OK.sum()),
                   per_day={a: rec[a] for a in ARMS}),
              open(os.path.join(config.WORK_DIR, 'dependence_scores.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('\nfinished in %.1f min, results in rank_dependence.json' % ((time.time() - t0) / 60))

if __name__ == '__main__':
    main()
