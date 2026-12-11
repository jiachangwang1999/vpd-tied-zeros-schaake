# -*- coding: utf-8 -*-
"""
Per-day metrics of every ordering, run once for the whole test period.

Writes one record per test day holding, for each ordering, the number of
isolated wet positions, the cell-wise fair CRPS and the spatial indices. The
file is written for inspection; nothing else reads it, and the script is not
part of the chain in run/. It also carries the exploratory arms that order the
members against the raw ensemble, which need the 50-member forecast file and
two caches that this package does not ship. block_crps and audit import the
neighbor sum and the fair score from here.

Usage: NDAY=731 STEP=1 NPROC=8 python daily_metrics.py
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import numpy as np
from scipy.ndimage import label, convolve
from scipy.ndimage import convolve as ndconv
from multiprocessing import Pool

import isolated_cells as IA
import spatial_indices as SA
import rank_dependence as RV
import member_fields as D4

OUTJSON = 'daily_counts.json'
NDAY = int(os.environ.get('NDAY', 731))
STEP = int(os.environ.get('STEP', 1))
NPROC = int(os.environ.get('NPROC', 10))
CHK = bool(os.environ.get('CHK'))
M = 50
ARMS = ['scc', 'rnd', 'trc', 'vpd', 'ecc_rnd', 'ecc_trc', 'ecc_vpd', 'trc5']
DAYS = [i for i in range(0, 731, STEP)][:NDAY]

DAT = config.DATA_DIR
NCP = os.path.join(DAT, "ecmwf_ens_test_50mem.nc")
RANKP = os.path.join(DAT, "fc_vpd", "fc_vpd_rank.npy")
NNP = os.path.join(DAT, "_prep", "nn_index_cache.npz")

H, W = IA.H, IA.W
LM = IA.LANDM
LID = IA.LID
CONN8 = np.ones((3, 3), bool)
M8, _ = RV.fixed_masks()
COLLAND = np.arange(IA.N)
ONES = np.ones((3, 3), np.int16)

ISO_THRS = [('z', 1e-12), ('01', 0.1), ('02', 0.2)]
NOBJ_THRS = [('q', 'q95'), ('02', 0.2), ('10', 1.0)]
BLKS = [5, 10, 20, 44]

_BLK = {}
for BLK in BLKS:
    ny, nx = H // BLK, W // BLK
    lb = LM[:ny * BLK, :nx * BLK].reshape(ny, BLK, nx, BLK)
    cnt = lb.sum((1, 3)).astype(np.float64)
    ok = cnt >= 0.90 * BLK * BLK
    _BLK[BLK] = (ny, nx, cnt, ok, int(ok.sum()))

_G = {}

def _init():
    import netCDF4 as nc4
    ds = nc4.Dataset(NCP)
    _G['ds'] = ds
    _G['tp'] = ds.variables['ecmwf_tp']
    z = np.load(NNP)
    _G['nn'] = np.asarray(z['nn_idx'], np.int64)
    _G['rank'] = np.load(RANKP, mmap_mode='r')

def nbsum(Tt, size=3):
    K = np.ones((size, size), np.float64)
    out = np.empty((Tt.shape[0], Tt.shape[1]), np.float64)
    for k in range(Tt.shape[0]):
        G = IA.to_grid(Tt[k]).astype(np.float64)
        G[~np.isfinite(G)] = 0.0
        out[k] = ndconv(G, K, mode='constant', cval=0.0).reshape(-1)[IA.LID]
    return out

def boxmean(G, BLK):
    ny, nx, cnt, ok, _ = _BLK[BLK]
    s = np.where(np.isfinite(G), G, 0.0)[:ny * BLK, :nx * BLK].reshape(ny, BLK, nx, BLK).sum((1, 3))
    return (s[ok] / cnt[ok]).astype(np.float64)

def crps_fair(x, o, plain=False):
    x = np.sort(np.asarray(x, np.float64))
    m = x.size
    a = np.mean(np.abs(x - o))
    s = float(np.sum((2 * np.arange(1, m + 1) - m - 1) * x))
    return a - s / (m * m if plain else m * (m - 1))

def iso_cnt(G, thr):
    wet = G > thr
    w8 = convolve(wet.astype(np.int16), ONES, mode='constant', cval=0) - wet.astype(np.int16)
    return int((wet & (w8 == 0)).reshape(-1)[LID].sum())

def nobj_of(G, thr):
    _, n = label(G >= thr, structure=CONN8)
    return int(n)

def one_member(G, thr_q):
    d = {}
    for tag, th in ISO_THRS:
        d['iso' + tag] = iso_cnt(G, th)
    d['tri'] = float(RV.tri_field(G)[M8].mean())
    for tag, th in NOBJ_THRS:
        d['nobj' + tag] = nobj_of(G, thr_q if th == 'q95' else th)
    for BLK in BLKS:
        d['b%d' % BLK] = boxmean(G, BLK)
    return d

def day_job(t):
    D = IA.gen2(t)
    o_raw = D['o']
    OG = SA.griddify(np.asarray(o_raw, np.float64))
    yraw = np.asarray(D['y'], np.float32)
    ys = np.sort(yraw, axis=0)
    Tt = D['Tt']
    Vp = D['Vp']
    rnd = np.random.default_rng(12345 + t).random(Tt.shape)
    rk = dict(rnd=SA.invert(SA.order_key(Tt, rnd, rnd)).astype(np.uint8),
              trc=SA.invert(SA.order_key(Tt, nbsum(Tt, 3), rnd)).astype(np.uint8),
              trc5=SA.invert(SA.order_key(Tt, nbsum(Tt, 5), rnd)).astype(np.uint8),
              vpd=SA.invert(SA.order_key(Tt, -Vp, rnd)).astype(np.uint8))

    raw = np.asarray(_G['tp'][:, t, :], np.float32)          # (50, N)
    V = np.asarray(_G['rank'][t][:, _G['nn']]).astype(np.int16)
    nb = nbsum(raw, 3)
    rk['ecc_rnd'] = SA.invert(np.lexsort((rnd, raw), axis=0)).astype(np.uint8)
    rk['ecc_trc'] = SA.invert(SA.order_key(raw, nb, rnd)).astype(np.uint8)
    rk['ecc_vpd'] = SA.invert(np.lexsort((-V, raw), axis=0)).astype(np.uint8)

    if CHK:
        _selfcheck(t, raw, V, nb, rk, ys)

    del D, o_raw, Tt, Vp, rnd, raw, V, nb

    v07 = OG[LM] > 0.2
    thr_q = float(np.percentile(OG[LM][v07], 95)) / 15.0 if v07.sum() >= 100 else np.nan

    o = one_member(OG, thr_q)
    o = {k: v for k, v in o.items() if not k.startswith('b')}
    o['blk'] = {BLK: boxmean(OG, BLK) for BLK in BLKS}
    o['thr_q'] = thr_q

    out = dict(t=int(t), date=IA.date_of(t), obs=o, arms={})
    for a in ARMS:
        R = []
        BB = {BLK: [] for BLK in BLKS}
        for m in range(M):
            G = SA.griddify(yraw[m] if a == 'scc' else ys[rk[a][m], COLLAND])
            d = one_member(G, thr_q)
            for BLK in BLKS:
                BB[BLK].append(d.pop('b%d' % BLK))
            R.append(d)
        rec = {k: float(np.mean([r[k] for r in R])) for k in R[0]}
        for BLK in BLKS:
            X = np.array(BB[BLK])
            ob = o['blk'][BLK]
            rec['crpsb%d' % BLK] = float(np.mean([crps_fair(X[:, b], ob[b])
                                                  for b in range(X.shape[1])]))
            rec['crpsp%d' % BLK] = float(np.mean([crps_fair(X[:, b], ob[b], plain=True)
                                                  for b in range(X.shape[1])]))
            sp = X.std(axis=0, ddof=1)
            er = np.abs(X.mean(axis=0) - ob)
            rec['sprd%d' % BLK] = float(np.mean(sp))
            rec['err%d' % BLK] = float(np.mean(er))
        rec.pop('thr_q', None)
        out['arms'][a] = rec

    ob = {k: v for k, v in o.items() if k not in ('blk',)}
    ob = {k: (float(v) if not isinstance(v, dict) else v) for k, v in ob.items()}
    out['obs'] = ob
    print('  t=%3d %s | iso02 ' % (t, out['date']) +
          ' / '.join('%.0f' % out['arms'][a]['iso02'] for a in ARMS) +
          ' | RD ' + ' / '.join('%.3f' % ((out['arms'][a]['tri'] - ob['tri']) /
                                          (out['arms'][a]['tri'] + ob['tri'])) for a in ARMS) +
          ' | c44 ' + ' / '.join('%.3f' % out['arms'][a]['crpsb44'] for a in ARMS), flush=True)
    return out

def _selfcheck(t, raw, V, nb, rk, ys):
    for a in ('ecc_rnd', 'ecc_trc', 'ecc_vpd'):
        R = rk[a].astype(np.int16)
        ok_perm = bool(np.all(R.sum(0) == 1225) and np.all(R.max(0) == 49) and np.all(R.min(0) == 0))
        print('    [CHK] t=%d %-8s ranks form a permutation: %s' % (t, a, ok_perm), flush=True)
        assert ok_perm
    for a in ('ecc_trc', 'ecc_vpd'):
        A = np.sort(ys[rk[a], COLLAND], axis=0)
        print('    [CHK] %s multiset of the marginal unchanged: %s' % (a, bool(np.array_equal(A, ys))), flush=True)
        assert np.array_equal(A, ys)
    dry = np.where((raw == 0).all(0))[0]
    if dry.size:
        j = int(dry[0])
        who_driest = int(np.argmax(V[:, j]))
        r = int(rk['ecc_vpd'][who_driest, j])
        print('    [CHK] all-zero cell j=%d: driest member (rank %d) takes value %d'
              % (j, int(V[who_driest, j]), r), flush=True)
        assert r < 25
        o = np.argsort(nb[:, j], kind='stable')
        v = nb[o, j]
        rr = rk['ecc_trc'][o, j].astype(np.int16)
        bd = np.nonzero(np.diff(v) != 0)[0]
        segs = np.split(rr, bd + 1)
        mono = all(int(a.max()) < int(b.min()) for a, b in zip(segs[:-1], segs[1:]))
        print('    [CHK] all-zero cell j=%d: ranks ordered by neighborhood sum %s (%d groups)'
              % (j, mono, len(segs), int(rr[-1])), flush=True)
        assert mono

def main():
    t0 = time.time()
    print('day %d (%s to %s), %d members, orderings %s, %d processes'
          % (len(DAYS), IA.date_of(DAYS[0]), IA.date_of(DAYS[-1]), M,
             '/'.join(ARMS), NPROC), flush=True)
    recs = []
    with Pool(NPROC, initializer=_init, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(day_job, DAYS), 1):
            recs.append(r)
            if i % 25 == 0:
                el = time.time() - t0
                print('  ... %d/%d days, %.1f min used, about %.1f min in total'
                      % (i, len(DAYS), el / 60, el / 60 * len(DAYS) / i), flush=True)
    recs.sort(key=lambda r: r['t'])
    json.dump(dict(days=DAYS, arms=ARMS, n_mem=M, n_day=len(recs), recs=recs),
              open(os.path.join(config.WORK_DIR, OUTJSON), 'w', encoding='utf-8'),
              ensure_ascii=False)
    print('%d days done in %.1f min -> %s' % (len(recs), (time.time() - t0) / 60, OUTJSON), flush=True)

if __name__ == '__main__':
    main()
