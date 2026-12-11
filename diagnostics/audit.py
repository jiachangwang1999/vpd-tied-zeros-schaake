# -*- coding: utf-8 -*-
"""
Independent checks of the two numerical chains.

Each quantity is recomputed by a second, deliberately different route and
the two results are compared bit by bit:

    A1  the shuffle as a permutation of the calibrated members
    A2  the neighborhood sum by convolution and by an integral image
    A3  the direction of the keys (rainfall up = wetter, VPD up = drier)
    A4  the isolated cells by four algorithms
    A5  the block definition and the land mask
    A6  the fair CRPS by a vectorised form and by a double sum
    A7  the numbers in the tables against a direct recomputation
    A8  the sensitivity of the isolated count to the wet threshold
"""
import os
import sys
import json
import numpy as np
from scipy.ndimage import label, convolve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA          # noqa: E402
import spatial_indices as SA        # noqa: E402
import daily_metrics as D7              # noqa: E402

M = 50
ARMS = ['rnd', 'trc', 'vpd']
CONN8 = np.ones((3, 3), bool)
ONES = np.ones((3, 3), np.int16)
DAYS = [0, 92, 400]
BLK = 20
H, W = IA.H, IA.W
LID = IA.LID
ny, nx = H // BLK, W // BLK
lb = IA.LANDM[:ny * BLK, :nx * BLK].reshape(ny, BLK, nx, BLK)
cnt = lb.sum((1, 3)).astype(np.float64)
ok = cnt >= 0.90 * BLK * BLK

ok_all = True

def chk(name, cond, detail=''):
    global ok_all
    ok_all = ok_all and bool(cond)
    print('  [%s] %-56s %s' % ('PASS' if cond else 'FAIL', name, detail))

def setup(t):
    D = IA.gen2(t)
    y = np.asarray(D['y'], np.float32)
    ys = np.sort(y, axis=0)
    Tt, Vp = D['Tt'], D['Vp']
    rnd = np.random.default_rng(12345 + t).random(Tt.shape)
    rk = dict(rnd=SA.invert(SA.order_key(Tt, rnd, rnd)).astype(np.uint8),
              trc=SA.invert(SA.order_key(Tt, D7.nbsum(Tt, 3), rnd)).astype(np.uint8),
              vpd=SA.invert(SA.order_key(Tt, -Vp, rnd)).astype(np.uint8))
    return D, y, ys, Tt, Vp, rnd, rk, np.arange(IA.N)

# ================= A1-A3 =================
print('=' * 92)
print('A1-A3  shuffle fidelity / neighborhood key / direction')
print('=' * 92)

def nb_cumsum(G):
    G = np.nan_to_num(np.asarray(G, np.float64), nan=0.0)
    Gp = np.pad(G, 1)
    P = np.zeros((Gp.shape[0] + 1, Gp.shape[1] + 1), np.float64)
    P[1:, 1:] = Gp.cumsum(0).cumsum(1)
    return P[3:, 3:] - P[:-3, 3:] - P[3:, :-3] + P[:-3, :-3]

for t in DAYS:
    D, y, ys, Tt, Vp, rnd, rk, idx = setup(t)
    print('--- t=%d (%s) ---' % (t, IA.date_of(t)))
    for a in ARMS:
        out = ys[rk[a], idx]
        chk('%s output is a permutation of the input values, bit for bit' % a,
            np.array_equal(np.sort(out, axis=0), ys))
        chk('%s the rank field is a permutation of 0..49' % a,
            np.array_equal(np.sort(rk[a], axis=0),
                           np.broadcast_to(np.arange(M, dtype=np.uint8)[:, None],
                                           rk[a].shape)))

    nb_a = D7.nbsum(Tt, 3)
    nb_b = np.stack([nb_cumsum(IA.to_grid(Tt[k])).reshape(-1)[LID] for k in range(M)])
    chk('nbsum (convolution) == 3x3 sum (integral image)', np.abs(nb_a - nb_b).max() < 1e-9,
        'max|Δ|=%.1e' % np.abs(nb_a - nb_b).max())

    zt = (Tt == 0.0)
    ncell = int(zt.all(axis=0).sum())
    bad_n = bad_v = 0
    for i in range(IA.N):
        if not zt[:, i].all():
            continue
        kk = nb_a[:, i]
        if np.unique(kk).size == kk.size:
            if not np.array_equal(np.argsort(np.argsort(kk)), rk['trc'][:, i]):
                bad_n += 1
        vv = Vp[:, i]
        if np.unique(vv).size == vv.size:
            rank_desc = (vv.size - 1) - np.argsort(np.argsort(vv))
            if not np.array_equal(rank_desc, rk['vpd'][:, i]):
                bad_v += 1
    chk('all-tied cells (%d): rainfall key up -> rank up' % ncell, bad_n == 0, 'counter-examples %d' % bad_n)
    chk('all-tied cells: VPD up -> rank down', bad_v == 0, 'counter-examples %d' % bad_v)

# ================= A4 =================
print()
print('=' * 92)
print('A4  isolated wet cells: four independent routes')
print('=' * 92)

def iso_conv(G, thr):
    wet = G > thr
    w8 = convolve(wet.astype(np.int16), ONES, mode='constant', cval=0) - wet.astype(np.int16)
    m = wet & (w8 == 0)
    return m, int(m.reshape(-1)[LID].sum())

def iso_label(G, thr):
    lab, _ = label(G > thr, structure=CONN8)
    sz = np.bincount(lab.ravel())
    sing = np.where(sz == 1)[0]
    sing = sing[sing > 0]
    return int((np.isin(lab, sing) & IA.LANDM).sum())

def iso_shift(G, thr):
    w = np.pad(G > thr, 1, constant_values=False)
    core = w[1:-1, 1:-1]
    nb = np.zeros(core.shape, bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nb |= w[1 + di:w.shape[0] - 1 + di, 1 + dj:w.shape[1] - 1 + dj]
    return int((core & ~nb & IA.LANDM).sum())

def iso_brute(G, thr, win):
    w = G > thr
    r0, r1, c0, c1 = win
    n = 0
    for i in range(r0, r1):
        for j in range(c0, c1):
            if not (w[i, j] and IA.LANDM[i, j]):
                continue
            if w[i - 1:i + 2, j - 1:j + 2].sum() == 1:
                n += 1
    return n

WIN = (300, 312, 300, 312)

for t in DAYS:
    D, y, ys, Tt, Vp, rnd, rk, idx = setup(t)
    print('--- t=%d ---' % t)
    GG = SA.griddify(np.asarray(D['o'], np.float64))
    m1, n1 = iso_conv(GG, 1e-12)
    n2 = iso_label(GG, 1e-12)
    n3 = iso_shift(GG, 1e-12)
    n4 = iso_brute(GG, 1e-12, WIN)
    nwin = int((m1 & IA.LANDM)[WIN[0]:WIN[1], WIN[2]:WIN[3]].sum())
    chk('obs  iso: convolution %d | label %d | shifts %d' % (n1, n2, n3), n1 == n2 == n3)
    chk('obs  iso: brute-force window %d = mask %d' % (n4, nwin), n4 == nwin)

    for a in ARMS:
        out = ys[rk[a], idx]
        c1, c2, c3 = [], [], []
        for mi in range(M):
            Gm = SA.griddify(np.asarray(out[mi], np.float64))
            c1.append(iso_conv(Gm, 1e-12)[1])
            c2.append(iso_label(Gm, 1e-12))
            c3.append(iso_shift(Gm, 1e-12))
        chk('%-4s iso: three routes agree over 50 members (mean %.1f)' % (a, np.mean(c1)), c1 == c2 == c3)

# ================= A5-A7 =================
print()
print('=' * 92)
print('A5 block definition / A6 fair CRPS / A7 values in the tables')
print('=' * 92)

def bvals(G):
    s = np.where(np.isfinite(G), G, 0.0)[:ny * BLK, :nx * BLK].reshape(ny, BLK, nx, BLK).sum((1, 3))
    return s[ok] / cnt[ok]

def crps_brute(x, o):
    x = np.asarray(x, np.float64)
    m = x.size
    t1 = np.abs(x - o).mean()
    s = 0.0
    for i in range(m):
        for j in range(m):
            if i != j:
                s += abs(x[i] - x[j])
    return t1 - s / (2.0 * m * (m - 1.0))

t = 92
D, y, ys, Tt, Vp, rnd, rk, idx = setup(t)
o = np.asarray(D['o'], np.float64)
OG = SA.griddify(o)

chk('number of valid blocks == 635', int(ok.sum()) == 635, 'found %d' % int(ok.sum()))
chk('fewest land points in a block %d >= 360 (90 pct)' % int(cnt[ok].min()), cnt[ok].min() >= 0.9 * BLK * BLK)

ob = bvals(OG)
J = json.load(open(os.path.join(config.WORK_DIR, 'block_scores.json'), encoding='utf-8'))
recs = {r['t']: r for r in J['recs']}
Z = np.load(os.path.join(config.WORK_DIR, 'block_scores.npz'))
row = list(J['days']).index(t)
bi = np.where(ok.reshape(-1))[0]
for j in (0, len(bi) // 2, len(bi) - 1):
    p = int(bi[j])
    a_, b_ = divmod(p, nx)
    sub = OG[a_ * BLK:(a_ + 1) * BLK, b_ * BLK:(b_ + 1) * BLK]
    lm = IA.LANDM[a_ * BLK:(a_ + 1) * BLK, b_ * BLK:(b_ + 1) * BLK]
    man = float(np.nanmean(sub[lm]))
    chk('block (%d,%d) hand mean %.6f = code %.6f' % (a_, b_, man, ob[j]),
        abs(man - ob[j]) < 1e-5)

X = {a: np.empty((M, ob.size)) for a in ARMS}
for a in ARMS:
    for mi in range(M):
        X[a][mi] = bvals(SA.griddify(np.asarray(ys[rk[a][mi], idx], np.float64)))

rs = np.random.default_rng(7)
cols = rs.choice(ob.size, 30, replace=False)
worst = 0.0
for a in ARMS:
    for c in cols:
        v = crps_brute(X[a][:, c], ob[c])
        vec = D7.crps_fair(X[a][:, c], ob[c])
        worst = max(worst, abs(v - vec))
chk('fair CRPS: closed form == O(M^2) brute force (30 blocks x 3 orderings)', worst < 1e-12, 'max|diff|=%.1e' % worst)

def crps_pairs(chunkX, ob_):
    M_, B_ = chunkX.shape
    dif = np.abs(chunkX[:, None, :] - chunkX[None, :, :])   # (M,M,B)
    s = dif.sum(axis=(0, 1))
    t1 = np.abs(chunkX - ob_[None, :]).mean(axis=0)
    return t1 - s / (2.0 * M_ * (M_ - 1.0))

a = 'rnd'
field = np.asarray(ys[rk[a], idx], np.float64)
acc = []
for i in range(0, IA.N, 5000):
    acc.append(crps_pairs(field[:, i:i + 5000], o[i:i + 5000]))
cr_all = np.concatenate(acc)
jv = recs[t]['arms'][a]['crpsb1']
chk('cell CRPS: json %.9f = mean pairwise distance %.9f' % (jv, cr_all.mean()),
    abs(jv - cr_all.mean()) < 2e-6)

base = cr_all
for b in ('trc', 'vpd'):
    fb = np.asarray(ys[rk[b], idx], np.float64)
    cb = np.concatenate([crps_pairs(fb[:, i:i + 5000], o[i:i + 5000])
                         for i in range(0, IA.N, 5000)])
    chk('BLK=1 anchor: %s cell CRPS identical to random, bit for bit' % b,
        np.allclose(cb, base, rtol=0, atol=1e-12), 'max|Δ|=%.1e' % np.abs(cb - base).max())
    chk('BLK=1 anchor: json %s crpsb1 == %.9f' % (b, cb.mean()),
        abs(recs[t]['arms'][b]['crpsb1'] - cb.mean()) < 2e-6)

a = 'vpd'
cv = crps_pairs(X[a], ob)
chk('1 degree block CRPS: pairwise %.6f = rank weights %.6f' % (cv.mean(), recs[t]['arms'][a]['crpsb20']),
    abs(cv.mean() - recs[t]['arms'][a]['crpsb20']) < 2e-6)

chk('degenerate ensemble (50 equal values): CRPS == |x-o|',
    abs(D7.crps_fair(np.full(50, 3.0), 5.0) - 2.0) < 1e-12,
    'gives %.10f' % D7.crps_fair(np.full(50, 3.0), 5.0))

J = json.load(open(os.path.join(config.WORK_DIR, 'block_scores.json'), encoding='utf-8'))
recs = {r['t']: r for r in J['recs']}
Z = np.load(os.path.join(config.WORK_DIR, 'block_scores.npz'))
row = list(J['days']).index(t)

for n in (5, 10, 20):
    for a in ARMS:
        jv = recs[t]['arms'][a]['crpsb%d' % n]
        nv = float(Z['%s%d' % (a, n)][row].mean())
        chk('t=%d %s crpsb%-2d: json %.6f = npz %.6f' % (t, a, n, jv, nv), abs(jv - nv) < 2e-6)

# ================= A8 =================
print()
print('=' * 92)
print('A8  trace values / threshold sensitivity')
print('=' * 92)
o = np.asarray(D['o'], np.float64)
print('  obs   0<y<1e-6 %.4f%% | 0<y<1e-3 %.4f%% | exactly 0 %.2f%%'
      % (100 * ((o > 0) & (o < 1e-6)).mean(), 100 * ((o > 0) & (o < 1e-3)).mean(),
         100 * (o == 0).mean()))
for a in ARMS:
    out = ys[rk[a], idx]
    print('  %-5s 0<y<1e-6 %.4f%% | 0<y<1e-3 %.4f%% | exactly 0 %.2f%%'
          % (a, 100 * ((out > 0) & (out < 1e-6)).mean(),
             100 * ((out > 0) & (out < 1e-3)).mean(), 100 * (out == 0).mean()))

print('  isolated count against the wet threshold (t=%d, member 0):' % t)
for thr in (1e-12, 1e-9, 1e-6, 1e-3, 0.2):
    vals = [iso_label(SA.griddify(np.asarray(ys[rk[a][0], idx], np.float64)), thr) for a in ARMS]
    print('    thr=%-8g  rnd %5d  nei %5d  vpd %5d' % (thr, *vals))

print()
print('  rainfall at the isolated cells themselves (t=%d, member 0):' % t)
for a in ARMS:
    G = SA.griddify(np.asarray(ys[rk[a][0], idx], np.float64))
    msk, _ = iso_conv(G, 1e-12)
    v = G[msk & IA.LANDM]
    if v.size:
        print('    %-4s n=%5d | median %.3f mm | 10/25/50/75/90 pct: %s | below 0.2 mm %.1f%%'
              % (a, v.size, np.median(v),
                 ' '.join('%.2f' % q for q in np.percentile(v, [10, 25, 50, 75, 90])),
                 100 * (v < 0.2).mean()))

print()
print('=' * 92)
print('overall: %s' % ('all checks passed' if ok_all else 'FAIL, see above'))
print('=' * 92)
