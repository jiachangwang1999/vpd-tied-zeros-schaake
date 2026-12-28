# -*- coding: utf-8 -*-
"""Independent checks for diagnostics/fair_crps_scales.py outputs."""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import csv
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
import config, isolated_cells as ia, template_sampling as TS  # noqa: E402

H, W, N = ia.H, ia.W, ia.N
LM = ia.LANDM
LID = ia.LID
M = 50
SCALES = [1, 2, 5, 10, 15, 20, 30, 40, 60]
METHODS = ['RND', 'NBR', 'VPD']
OUT = Path(config.WORK_DIR) / 'fair_crps_scales'
LOG = []
MET = {}


def note(s):
    print(s, flush=True)
    LOG.append(s)


def fair_sorted(X, o):
    S = np.sort(X, axis=0)
    m = S.shape[0]
    w = 2.0 * np.arange(1, m + 1) - m - 1.0
    return np.abs(S - o).mean(axis=0) - (w[:, None] * S).sum(axis=0) / (m * (m - 1.0))


def fair_direct(xm, o):
    d = np.abs(xm[:, None] - xm[None, :]).sum()
    return float(np.abs(xm - o).mean() - d / (2.0 * M * (M - 1.0)))


def date_of(t):
    return str(np.datetime64('2024-01-01', 'D') + np.timedelta64(t, 'D'))


def grids():
    out = {}
    for n in SCALES:
        ny, nx = H // n, W // n
        cnt = LM[:ny * n, :nx * n].reshape(ny, n, nx, n).sum((1, 3)).astype(np.float64)
        ok = cnt >= 0.90 * n * n
        out[n] = (ny, nx, cnt, ok)
    return out


LAY = grids()

# --- load and basic table checks ---
rows = list(csv.DictReader((OUT / 'daily.csv').open(encoding='utf-8')))
assert len(rows) == 731 * 9 * 3, len(rows)
dates = [date_of(t) for t in range(731)]
D = {}
for r in rows:
    key = (r['date'], int(r['scale_cells']), r['method'])
    assert key not in D, key
    D[key] = float(r['fair_crps_mm'])
    assert np.isfinite(D[key]) and D[key] >= 0
assert sorted(set(r['date'] for r in rows)) == dates
assert sorted(set(int(r['scale_cells']) for r in rows)) == SCALES
assert sorted(set(r['method'] for r in rows)) == sorted(METHODS)
note('daily.csv: 19,737 unique rows = 731 dates x 9 scales x 3 methods; all finite and >= 0')

# coverage independent
cov = {int(r['scale_cells']): r for r in csv.DictReader((OUT / 'coverage.csv').open(encoding='utf-8'))}
cov_metrics = {}
for n in SCALES:
    ny, nx, cnt, ok = LAY[n]
    land = int(cnt[ok].sum())
    assert int(cov[n]['complete_blocks']) == ny * nx
    assert int(cov[n]['valid_blocks']) == int(ok.sum())
    assert int(cov[n]['land_cells']) == land
    assert abs(float(cov[n]['land_fraction']) - land / N) < 1e-12
    assert int(cov[n]['blocks_at_threshold']) == int((cnt == 0.90 * n * n).sum())
    for r in rows:
        if int(r['scale_cells']) == n:
            assert int(r['valid_blocks']) == int(ok.sum())
            assert int(r['land_cells']) == land
    cov_metrics[n] = dict(valid=int(ok.sum()), land=land, frac=land / N)
    note(f'scale {n:>2} ({0.05 * n:.2f} deg): complete {ny * nx:>6}, valid {int(ok.sum()):>6}, '
         f'land {land:>6} ({100 * land / N:.2f}%)')
note('coverage.csv matches independent grid counts and constant per-scale masks in daily.csv')

# summary recomputation
summ = list(csv.DictReader((OUT / 'summary.csv').open(encoding='utf-8')))
assert len(summ) == 27
S = {}
for n in SCALES:
    means = {}
    for m in METHODS:
        v = np.array([D[(d, n, m)] for d in dates])
        means[m] = v.mean()
    for m in METHODS:
        r = next(x for x in summ if int(x['scale_cells']) == n and x['method'] == m)
        assert abs(float(r['mean_fair_crps_mm']) - means[m]) < 1e-12
        imp = 100.0 * (means['RND'] - means[m]) / means['RND']
        assert abs(float(r['improvement_vs_random_pct']) - imp) < 1e-9
        assert int(r['days']) == 731
        S[(n, m)] = means[m]
note('summary.csv reproduces daily means and improvements (tolerance 1e-9 percentage points)')

# point scale
point_ref = 0.8168838945337539
pt = np.array([[D[(d, 1, m)] for m in METHODS] for d in dates])
pdiff = np.max(np.ptp(pt, axis=1))
for m in METHODS:
    diff = abs(S[(1, m)] - point_ref)
    assert diff < 1e-7, (m, S[(1, m)], diff)
assert pdiff < 1e-9, pdiff
for m in METHODS:
    assert abs(next(float(x['improvement_vs_random_pct']) for x in summ
                    if int(x['scale_cells']) == 1 and x['method'] == m)) < 1e-9
MET['point_arm_max_abs_diff'] = float(pdiff)
MET['point_ref_max_abs_err'] = max(abs(S[(1, m)] - point_ref) for m in METHODS)
note(f'0.05 deg: max daily arm difference {pdiff:.3e}; max |mean - reference| '
     f'{MET["point_ref_max_abs_err"]:.3e}; improvements start at 0')

# 1 degree reference and daily official comparison
ref1 = {'RND': 0.6795369567003751, 'NBR': 0.6760144593911734, 'VPD': 0.6409650459494787}
refimp = {'NBR': 0.5183672903, 'VPD': 5.6762050056}
for m in METHODS:
    err = abs(S[(20, m)] - ref1[m])
    assert err < 1e-7, (m, S[(20, m)], err)
    if m != 'RND':
        imp = 100.0 * (S[(20, 'RND')] - S[(20, m)]) / S[(20, 'RND')]
        assert abs(imp - refimp[m]) < 1e-6, (m, imp)
note(f'1 deg means: ' + ', '.join(f'{m} {S[(20, m)]:.12f}' for m in METHODS))

off = {(r['date'], r['method']): r for r in csv.DictReader(
    (Path(config.WORK_DIR) / 'daily.csv').open())}
max_block = 0.0
max_point = 0.0
for i, d in enumerate(dates):
    for m in METHODS:
        max_block = max(max_block, abs(D[(d, 20, m)] - float(off[(d, m)]['block'])))
        max_point = max(max_point, abs(D[(d, 1, m)] - float(off[(d, m)]['point'])))
assert max_block < 1e-7, max_block
assert max_point < 1e-7, max_point
MET['daily_1deg_block_max_abs_err'] = float(max_block)
MET['daily_point_max_abs_err'] = float(max_point)
note(f'daily 1 deg vs work/daily.csv block: max abs diff {max_block:.3e}; '
     f'point max abs diff {max_point:.3e}')

z = np.load(Path(config.WORK_DIR) / 'block_scores.npz')
for k in ['obs20', 'rnd20', 'trc20', 'vpd20']:
    assert z[k].shape == (731, 635), (k, z[k].shape)
for j, m in enumerate(METHODS):
    zm = np.mean(z[['rnd20', 'trc20', 'vpd20'][j]], axis=1)
    ours = np.array([D[(d, 20, m)] for d in dates])
    err = float(np.max(np.abs(zm - ours)))
    assert err < 1e-7, (m, err)
    note(f'block_scores.npz {m}: max day-mean diff {err:.3e}')
    MET[f'npz_{m}_daily_mean_max_abs_err'] = err

# Independently recompute observed 1-degree block means for all days.
# The official block_scores.npz used diagnostics/block_crps.blockvals, whose
# observed grid is float32 and whose block sums are therefore float32.  Match
# that rule as well as the float64 rule used by fair_crps_scales.py.
ny, nx, cnt, ok = LAY[20]
max_obs32 = 0.0
max_obs64 = 0.0
for t in range(731):
    o = np.asarray(ia.GX.obs[t], np.float64)
    OG = np.zeros((H, W), np.float64)
    OG.ravel()[LID] = o
    ob64 = OG[:ny * 20, :nx * 20].reshape(ny, 20, nx, 20).sum(axis=(1, 3))[ok] / cnt[ok]
    OG32 = np.zeros(H * W, np.float32)
    OG32[LID] = o
    s32 = OG32.reshape(H, W)[:ny * 20, :nx * 20].reshape(ny, 20, nx, 20).sum(
        axis=(1, 3), dtype=np.float32)
    ob32 = s32[ok] / cnt[ok].astype(np.float64)
    max_obs32 = max(max_obs32, float(np.max(np.abs(ob32 - z['obs20'][t]))))
    max_obs64 = max(max_obs64, float(np.max(np.abs(ob64 - z['obs20'][t]))))
assert max_obs32 < 1e-9, max_obs32
MET['obs20_all_days_float32_rule_max_abs_err'] = float(max_obs32)
MET['obs20_all_days_float64_vs_official_max_abs_err'] = float(max_obs64)
note(f'block_scores.npz obs20 vs independent block means (all 731 days): '
     f'float32 official rule max abs diff {max_obs32:.3e}; '
     f'float64 block sum differs from official float32 sum by at most {max_obs64:.3e}')

# --- sampled day direct checks ---
obs_mean = ia.GX.obs.sum(axis=1, dtype=np.float64) / N
hi = int(np.argmax(obs_mean))
lo = int(np.argmin(obs_mean))
sample = sorted(set([59, 182, hi, lo]))
note('sample days: ' + ', '.join(f't={t} {date_of(t)} (domain mean {obs_mean[t]:.3f} mm)' for t in sample))

# shuf setup (same official DLL, independent call)
lib = ct.CDLL(str(config.SHUF_DLL))
lib.shuf.restype = None
idx = np.full(H * W, -1, np.int32)
bid = np.arange(N, dtype=np.int32)
idx[LID] = bid
g = np.pad(idx.reshape(H, W), 1, constant_values=-1)
nb = np.stack([g[i:i + H, j:j + W].ravel()[LID]
               for i in range(3) for j in range(3) if (i, j) != (1, 1)], 1).astype(np.int32)


def ptr(*xs):
    assert all(x.flags.c_contiguous for x in xs)
    return [x.ctypes.data_as(ct.c_void_p) for x in xs]


def fields(t):
    k, o, _, y = ia.calibrated_day(t)
    Y = np.zeros((4, 50, N), 'f4')
    Y[3] = y
    T, V = TS.templates(t)
    T = np.ascontiguousarray(T, np.float32)
    V = np.ascontiguousarray(V, np.float32)
    rnd = np.random.default_rng(12345 + t).random(T.shape)
    out = np.zeros((6, N, 50), 'f8')
    masks = np.zeros((7, N), 'u8')
    sc = np.zeros((4, N), 'f8')
    lib.shuf(N, N, *ptr(nb, bid, T, V, rnd, Y, out, masks, o, sc))
    return o, np.array(out[3:6], copy=True)


max_direct = 0.0
max_npz_blk = 0.0
max_daily_sample = 0.0
n_direct = 0
for t in sample:
    o, x = fields(t)
    OG = np.zeros((H, W), np.float64)
    OG.ravel()[LID] = o
    OG32 = np.zeros(H * W, np.float32)
    OG32[LID] = o
    OG32 = OG32.reshape(H, W)
    # per-scale observation block means and layout
    for j, m in enumerate(METHODS):
        Gm = np.zeros((H, W, M), np.float64)
        Gm.reshape(-1, M)[LID] = x[j]
        for n in SCALES:
            ny, nx, cnt, ok = LAY[n]
            if n == 1:
                Xb = np.ascontiguousarray(x[j].T).copy()
                ob = o
                scores = fair_sorted(Xb, ob)
            else:
                Sblk = Gm[:ny * n, :nx * n, :].reshape(ny, n, nx, n, M).sum(axis=(1, 3))
                B = Sblk[ok] / cnt[ok][:, None]
                Xb = np.ascontiguousarray(B.T)
                ob = (OG32[:ny * n, :nx * n].reshape(ny, n, nx, n).sum(axis=(1, 3))[ok]
                      / cnt[ok])
                scores = fair_sorted(Xb, ob)
            assert len(scores) == int(ok.sum())
            ds = abs(float(scores.mean()) - D[(date_of(t), n, m)])
            max_daily_sample = max(max_daily_sample, ds)
            assert ds < 1e-8, (t, n, m, ds)
            if n == 20:
                zn = z[['rnd20', 'trc20', 'vpd20'][j]][t]
                e = float(np.max(np.abs(scores - zn)))
                max_npz_blk = max(max_npz_blk, e)
                assert e < 1e-8, (t, m, e)
                eo = float(np.max(np.abs(ob - z['obs20'][t])))
                assert eo < 1e-8, (t, eo)

            # direct pair-sum check on pure-land and (if any) partial-land blocks
            okflat = np.flatnonzero(ok.ravel())
            counts = cnt.ravel()
            pure = okflat[counts[okflat] == n * n]
            part = okflat[counts[okflat] < n * n]
            picks = []
            if len(pure):
                picks.append(int(pure[0]))
            if len(part):
                picks.append(int(part[0]))
            if n == 1:
                picks = [int(okflat[0])]
            for flat in picks:
                by, bx = divmod(flat, nx)
                r0, c0 = by * n, bx * n
                msk = LM[r0:r0 + n, c0:c0 + n]
                xm = Gm[r0:r0 + n, c0:c0 + n, :][msk].mean(axis=0)
                obb = OG[r0:r0 + n, c0:c0 + n][msk].mean()
                fast = float(fair_sorted(xm[:, None].copy(), np.array([obb]))[0])
                direct = fair_direct(xm, obb)
                err = abs(fast - direct)
                max_direct = max(max_direct, err)
                assert err < 1e-10, (t, n, m, flat, err)
                n_direct += 1
        del Gm
    del x
MET['sample_direct_pair_max_abs_err'] = float(max_direct)
MET['sample_direct_checks'] = n_direct
MET['sample_daily_max_abs_err'] = float(max_daily_sample)
MET['sample_npz_block_max_abs_err'] = float(max_npz_blk)
note(f'sampled days: {n_direct} direct ordered-pair CRPS checks on pure/partial-land blocks, '
     f'max abs diff {max_direct:.3e}')
note(f'sampled days: max diff vs daily.csv {max_daily_sample:.3e}; '
     f'1 deg per-block vs block_scores.npz {max_npz_blk:.3e}')

(OUT / 'verification.json').write_text(json.dumps(MET, indent=2))
(OUT / 'verification.txt').write_text('\n'.join(LOG + ['ALL FAIR-CRPS SCALE CHECKS PASSED']) + '\n')
note('ALL FAIR-CRPS SCALE CHECKS PASSED')
