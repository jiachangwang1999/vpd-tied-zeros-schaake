# -*- coding: utf-8 -*-
"""Fair CRPS of block-averaged rainfall at nine spatial aggregation scales.

window7_v1 inputs (2024-2025, 731 days) and the three tie-breaking methods
(Random, Neighboring rainfall, VPD).  Block scales change only the scoring
aggregation after shuffling; the tie-breaking neighbourhoods stay fixed.

Usage (from the package root):
    python diagnostics/fair_crps_scales.py
Optional environment variables:
    FAIR_CRPS_NPROC   worker processes (default 5)
    FAIR_CRPS_DAYS    comma-separated day indices, for testing only
"""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import csv
import ctypes as ct
import hashlib
import json
import time
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(base))
import config, isolated_cells as ia, template_sampling as TS  # noqa: E402
import block_crps as BC  # noqa: E402  (scoring function and grid constants)

H, W, N = BC.H, BC.W, ia.N
LM = BC.LM
LID = BC.LID
M = 50
SCALES = [1, 2, 5, 10, 15, 20, 30, 40, 60]
SCALE_DEG = {n: 0.05 * n for n in SCALES}
THRESHOLD = 0.90
METHODS = ['RND', 'NBR', 'VPD']
NDAY = 731
NDATE0 = '2024-01-01'

outdir = Path(config.WORK_DIR) / 'fair_crps_scales'
daysdir = outdir / 'days'
DLL = Path(config.SHUF_DLL)

# grid layout for each scale, from the 0.05 degree grid origin (0, 0)
LAY = {}
for n in SCALES:
    ny, nx = H // n, W // n
    lb = LM[:ny * n, :nx * n].reshape(ny, n, nx, n)
    cnt = lb.sum((1, 3)).astype(np.float64)
    ok = cnt >= THRESHOLD * n * n
    LAY[n] = (ny, nx, cnt, ok)

lib = ct.CDLL(str(DLL))
lib.shuf.restype = None
lib.iso.restype = None

bid = np.arange(N, dtype=np.int32)
_idx = np.full(H * W, -1, dtype=np.int32)
_idx[LID] = bid
_g = np.pad(_idx.reshape(H, W), 1, constant_values=-1)
nb = np.stack([_g[i:i + H, j:j + W].ravel()[LID]
               for i in range(3) for j in range(3) if (i, j) != (1, 1)], 1).astype(np.int32)
assert nb.shape == (N, 8)


def ptr(*xs):
    assert all(x.flags.c_contiguous for x in xs)
    return [x.ctypes.data_as(ct.c_void_p) for x in xs]


def coverage_rows():
    cellmean = np.asarray(ia.GX.obs, np.float64).mean(axis=0)
    rows = []
    for n in SCALES:
        ny, nx, cnt, ok = LAY[n]
        land = int(cnt[ok].sum())
        b = np.zeros((ny, nx), bool)
        b[ok] = True
        incblock = np.repeat(np.repeat(b, n, axis=0), n, axis=1)
        incl = np.zeros((H, W), bool)
        incl[:ny * n, :nx * n] = incblock
        incl = incl.ravel()[LID]
        rows.append(dict(
            scale_cells=n, scale_deg=SCALE_DEG[n],
            complete_blocks=int(ny * nx), valid_blocks=int(ok.sum()),
            land_cells=land, land_fraction=land / N,
            threshold_land_cells=THRESHOLD * n * n,
            blocks_at_threshold=int((cnt == THRESHOLD * n * n).sum()),
            mean_observed_rainfall_included_mm=float(cellmean[incl].mean()),
            mean_observed_rainfall_excluded_mm=float(cellmean[~incl].mean()) if (~incl).any() else float('nan'),
        ))
    return rows


def settings():
    return dict(version='fair_crps_scales_v1', template='window7_v1',
                days=NDAY, first_date=NDATE0, members=M,
                scales=SCALES, land_threshold=THRESHOLD, methods=METHODS,
                block_rule='unoverlapping n x n blocks from grid origin; '
                           'trailing rows/cols dropped; land cells >= 0.9 n^2; '
                           'n=1 keeps all land cells',
                obs_block_rule='float32 observed grid and float32 block sum, '
                               'as diagnostics/block_crps.blockvals')


def settings_hash():
    blob = json.dumps(settings(), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


SETTINGS_HASH = settings_hash()


def day_scores(t):
    """Return {method: {scale: daily mean fair CRPS}} for day index t."""
    k, o, _, y = ia.calibrated_day(t)
    Y = np.zeros((4, 50, N), 'f4')
    Y[3] = y
    del y
    T, V = TS.templates(t)
    T = np.ascontiguousarray(T, np.float32)
    V = np.ascontiguousarray(V, np.float32)
    rnd = np.random.default_rng(12345 + t).random(T.shape)
    out = np.zeros((6, N, 50), 'f8')
    masks = np.zeros((7, N), 'u8')
    sc = np.zeros((4, N), 'f8')
    lib.shuf(N, N, *ptr(nb, bid, T, V, rnd, Y, out, masks, o, sc))
    x = np.array(out[3:6], copy=True)   # (3 arms, N cells, 50 members)
    del out, T, V, rnd, Y, masks, sc

    # Observation block means follow diagnostics/block_crps.blockvals: the
    # observed grid is float32 and the block sum stays float32 before the
    # division, which reproduces the official 1 degree block scores exactly.
    OG = np.zeros(H * W, 'f4')
    OG[LID] = o
    OG = OG.reshape(H, W)
    ob = {1: o}
    for n in SCALES[1:]:
        ny, nx, cnt, ok = LAY[n]
        s = OG[:ny * n, :nx * n].reshape(ny, n, nx, n).sum(axis=(1, 3))
        ob[n] = s[ok] / cnt[ok]
    del OG

    res = {}
    for j, m in enumerate(METHODS):
        xa = x[j]
        d = {}
        c, _, _ = BC.crps_fair_vec(np.ascontiguousarray(xa.T), o)
        d[1] = float(c.mean())
        G = np.zeros((H, W, M), 'f8')
        G.reshape(-1, M)[LID] = xa
        for n in SCALES[1:]:
            ny, nx, cnt, ok = LAY[n]
            S = G[:ny * n, :nx * n, :].reshape(ny, n, nx, n, M).sum(axis=(1, 3))
            B = S[ok] / cnt[ok][:, None]
            c, _, _ = BC.crps_fair_vec(np.ascontiguousarray(B.T), ob[n])
            d[n] = float(c.mean())
        del G
        for n in SCALES:
            assert np.isfinite(d[n]) and d[n] >= 0.0
        res[m] = d
    del x, ob
    point_diff = max(res[m][1] for m in METHODS) - min(res[m][1] for m in METHODS)
    assert point_diff < 1e-9, (t, point_diff)
    return res, point_diff


def date_of(t):
    return str(np.datetime64(NDATE0, 'D') + np.timedelta64(t, 'D'))


def job(t):
    f = daysdir / f'{t:03d}.json'
    if f.exists():
        try:
            old = json.loads(f.read_text())
            if old.get('settings_hash') == SETTINGS_HASH and old.get('t') == t:
                return t, True
        except Exception:
            pass
    res, pdiff = day_scores(t)
    rec = dict(t=int(t), date=date_of(t), settings_hash=SETTINGS_HASH,
               arms={m: {str(n): res[m][n] for n in SCALES} for m in METHODS},
               point_max_abs_diff=pdiff)
    tmp = f.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, f)
    return t, False


def write_summaries():
    recs = [json.loads((daysdir / f'{t:03d}.json').read_text()) for t in range(NDAY)]
    cov = {r['scale_cells']: r for r in coverage_rows()}
    with (outdir / 'daily.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['date', 'day_index', 'scale_cells', 'scale_deg', 'method',
                    'fair_crps_mm', 'valid_blocks', 'land_cells'])
        for r in recs:
            for n in SCALES:
                for m in METHODS:
                    w.writerow([r['date'], r['t'], n, SCALE_DEG[n], m,
                                '%.12g' % r['arms'][m][str(n)],
                                cov[n]['valid_blocks'], cov[n]['land_cells']])
    with (outdir / 'coverage.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(coverage_rows()[0].keys()))
        w.writeheader()
        for r in coverage_rows():
            w.writerow(r)
    summ = []
    for n in SCALES:
        means = {m: float(np.mean([r['arms'][m][str(n)] for r in recs])) for m in METHODS}
        for m in METHODS:
            summ.append(dict(scale_cells=n, scale_deg=SCALE_DEG[n],
                             valid_blocks=cov[n]['valid_blocks'],
                             land_cells=cov[n]['land_cells'],
                             land_fraction=cov[n]['land_fraction'],
                             method=m, days=NDAY,
                             mean_fair_crps_mm=means[m],
                             improvement_vs_random_pct=100.0 * (means['RND'] - means[m]) / means['RND']))
    with (outdir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        for r in summ:
            w.writerow(r)
    return summ


def main():
    outdir.mkdir(parents=True, exist_ok=True)
    daysdir.mkdir(exist_ok=True)
    (outdir / 'settings.json').write_text(json.dumps(
        dict(settings(), settings_hash=SETTINGS_HASH), indent=2))
    only = os.environ.get('FAIR_CRPS_DAYS')
    if only:
        todo = [int(x) for x in only.split(',')]
        print('TEST days', todo, 'settings', SETTINGS_HASH, flush=True)
        for t in todo:
            st = time.time()
            res, pd = day_scores(t)
            print(t, date_of(t), 'point_diff', pd, 'sec', round(time.time() - st, 2),
                  'RND', {n: round(res['RND'][n], 8) for n in SCALES}, flush=True)
        return
    nproc = int(os.environ.get('FAIR_CRPS_NPROC', 5))
    t0 = time.time()
    todo = [t for t in range(NDAY)
            if not (daysdir / f'{t:03d}.json').exists()
            or json.loads((daysdir / f'{t:03d}.json').read_text()).get('settings_hash') != SETTINGS_HASH]
    print(f'{len(todo)} days to compute, {nproc} workers, settings {SETTINGS_HASH}', flush=True)
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        done = 0
        with ProcessPoolExecutor(nproc) as pool:
            for t, cached in pool.map(job, todo):
                done += 1
                if done % 20 == 0 or done == 1 or done == len(todo):
                    el = time.time() - t0
                    print(f'  {done}/{len(todo)} t={t} cached={cached} '
                          f'{el / 60:.1f} min, eta {el / done * (len(todo) - done) / 60:.1f} min',
                          flush=True)
    summ = write_summaries()
    print('\nsummary (mean fair CRPS, mm):')
    for n in SCALES:
        vals = {r['method']: r for r in summ if r['scale_cells'] == n}
        print('%3d %5.2f deg  blocks %5d  land %5.1f%%  ' % (
            n, SCALE_DEG[n], vals['RND']['valid_blocks'], 100 * vals['RND']['land_fraction'])
            + '  '.join('%s %.6f (%+.3f%%)' % (m, vals[m]['mean_fair_crps_mm'],
                                              vals[m]['improvement_vs_random_pct'])
                        for m in METHODS), flush=True)
    print('done in %.1f min' % ((time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
