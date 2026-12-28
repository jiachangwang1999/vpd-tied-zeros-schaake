# -*- coding: utf-8 -*-
"""WorkBuddy 2026-12-22. Full national run of the tie-breaking seed sensitivity.

From the repository root:
    cc -O3 -march=native -shared diagnostics/tie_seed.c -o work/tie_seed_sensitivity/tie_seed.dll
    python diagnostics/tie_seed_run.py --day0
    python diagnostics/tie_seed_run.py

731 days x 11 rounds (k=0 formal baseline + k=1..10 new independent streams) x 4 arms.
Each day is cached atomically in work/tie_seed_sensitivity/days/NNN.json and skipped
on restart when its settings hash matches. Formal files are read only.
"""
import os
import sys
import json
import time
import ctypes as ct
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import tie_seed_common as C  # noqa: E402

NPROC = int(os.environ.get('NPROC', 6))
PERCELL_DAYS = (0, 168, 365, 730)
OBS_CHECK_DAYS = (0, 59, 365, 730)

_S = {}


def init_worker():
    if _S:
        return _S
    import config
    import isolated_cells as IA
    import template_sampling as TS
    import local_vs as lv
    import block_crps as bc
    import spatial_indices as sa
    from scipy import sparse

    lib = ct.CDLL(str(C.DLL))
    lib.tie_neighsum.restype = None
    lib.tie_neighsum.argtypes = [ct.c_int] + [ct.c_void_p] * 3
    lib.tie_base.restype = ct.c_int
    lib.tie_base.argtypes = [ct.c_int] + [ct.c_void_p] * 6
    lib.tie_arm.restype = ct.c_int
    lib.tie_arm.argtypes = ([ct.c_int] + [ct.c_void_p] * 12 + [ct.c_int] + [ct.c_void_p] * 3)
    lib.tie_iso.restype = None
    lib.tie_iso.argtypes = [ct.c_int] + [ct.c_void_p] * 3
    lib.tie_vs.restype = ct.c_double
    lib.tie_vs.argtypes = [ct.c_int] + [ct.c_void_p] * 4

    N, H, W = IA.N, IA.H, IA.W
    nb = np.ascontiguousarray(lv.nb, 'i4')
    assert nb.shape == (N, 8)
    aa, bb = [np.ascontiguousarray(v, 'i4') for v in (lv.a, lv.b)]
    assert len(aa) == len(bb) == 1110013

    ids = IA.LID
    ny, nx, counts, ok = bc.BLKINFO[20]
    counts_ok = np.ascontiguousarray(counts[ok], 'f8')
    valid = (ids // W < ny * 20) & (ids % W < nx * 20)
    blockid = ((ids // W) // 20) * nx + (ids % W) // 20
    blockid = np.where(valid, blockid, 0)
    okcols = np.flatnonzero(ok.ravel())
    colmap = np.full(ny * nx, -1, np.int32)
    colmap[okcols] = np.arange(len(okcols))
    col = colmap[blockid]
    m = valid & (col >= 0)
    BM = sparse.csr_matrix((np.ones(int(m.sum()), np.float64),
                            (np.flatnonzero(m), col[m])),
                           shape=(N, len(okcols)))
    assert BM.shape == (N, 635) and BM.nnz == int(m.sum())

    ref = C.read_json(C.WORK / 'over_zeroed_contingency.json')['per_day']
    assert len(ref) == C.NDAY

    _S.update(dict(config=config, IA=IA, TS=TS, lv=lv, bc=bc, sa=sa, lib=lib, N=N, H=H, W=W,
                   nb=nb, aa=aa, bb=bb, BM=BM, counts_ok=counts_ok, ref=ref))
    return _S


def ptr(*xs):
    assert all(x.flags.c_contiguous for x in xs), [(x.shape, x.flags.c_contiguous) for x in xs]
    return [x.ctypes.data_as(ct.c_void_p) for x in xs]


def is_valid_cache(path):
    try:
        o = C.read_json(path)
    except Exception:
        return False
    if o.get('settings_hash') != C.HASH:
        return False
    rows = o.get('rows', [])
    if len(rows) != len(C.ROUNDS) * len(C.METHODS):
        return False
    need = ('round', 't', 'date', 'method', 'iso_total', 'iso_dry', 'iso_wet',
            'wet_total', 'paired_dry_total', 'paired_wet_total', 'vs', 'block')
    return all(all(k in r for k in need) for r in rows)


def process_day(t):
    if not _S:
        init_worker()
    IA, TS, bc, sa, lib = _S['IA'], _S['TS'], _S['bc'], _S['sa'], _S['lib']
    N, nb, aa, bb, BM, counts_ok, ref = (_S['N'], _S['nb'], _S['aa'], _S['bb'],
                                         _S['BM'], _S['counts_ok'], _S['ref'])
    f = C.DAYS_DIR / ('%03d.json' % t)
    if is_valid_cache(f):
        return ('cached', t, 0.0)
    t0 = time.time()
    _, o, _, y = IA.calibrated_day(t)
    Ys = np.ascontiguousarray(np.sort(np.asarray(y, 'f4'), axis=0).T)  # (N,50) float32
    del y
    T, V = TS.templates(t)
    T = np.ascontiguousarray(T, 'f4')
    V = np.ascontiguousarray(V, 'f4')
    assert T.shape == V.shape == (50, N)
    U0 = np.ascontiguousarray(TS.jitter(t, N), 'f8')
    assert U0.shape == (50, N)
    assert np.array_equal(U0, np.random.default_rng(12345 + t).random((50, N)))

    S = np.empty((50, N), 'f8')
    lib.tie_neighsum(N, *ptr(nb, T, S))

    baseX = np.empty((N, 50), 'f8')
    baseWet = np.empty(N, 'u8')
    baseDry = np.empty(N, 'u8')
    rc = lib.tie_base(N, *ptr(T, U0, Ys, baseX, baseWet, baseDry))
    assert rc == 0, rc

    nt = np.ascontiguousarray((T == 0).sum(0), 'u1')
    c = np.ascontiguousarray((Ys == 0).sum(1), 'u1')
    e = np.maximum(nt.astype(np.int16) - c.astype(np.int16), 0).astype('u1')
    assert int(e.sum()) == ref[t]['rnd']['nov0'], (t, int(e.sum()), ref[t]['rnd']['nov0'])
    assert int((50 - c).sum()) == ref[t]['rnd']['nwet0']

    o64 = np.ascontiguousarray(o, 'f8')
    assert np.isfinite(o64).all() and o64.min() >= 0
    obs = bc.blockvals(sa.griddify(o), 20)
    if t in OBS_CHECK_DAYS:
        pre = np.load(C.WORK / 'block_scores.npz')['obs20'][t]
        assert np.array_equal(obs, pre), ('obs20 mismatch', t)

    ref_wet = ref[t]['rnd']['nwet0']
    ref_pair = ref[t]['rnd']['nov0']
    percell = t in PERCELL_DAYS
    if percell:
        Y64 = Ys.astype(np.float64)
        e64 = e.astype(np.int64)
    checks = dict(percell=bool(percell), obs20=bool(t in OBS_CHECK_DAYS), max_abs_margin=0.0)
    rows = []
    for k in C.ROUNDS:
        if k == 0:
            U = U0
            W = np.ascontiguousarray(C.draw(0, t, 1), 'f8')
        else:
            U = np.ascontiguousarray(C.draw(k, t, 0), 'f8')
            W = np.ascontiguousarray(C.draw(k, t, 1), 'f8')
        for arm, name in enumerate(C.METHODS):
            X = np.empty((N, 50), 'f8')
            wet = np.empty(N, 'u8')
            dry = np.empty(N, 'u8')
            rc = lib.tie_arm(N, *ptr(T, V, S, U, W, Ys, nt, c, e, baseX, baseWet, baseDry),
                             arm, *ptr(X, wet, dry))
            assert rc == 0, ('tie_arm', t, k, name, rc)
            alone = np.empty(N, 'u8')
            lib.tie_iso(N, *ptr(nb, wet, alone))
            iso = int(np.bitwise_count(alone).sum())
            dry_iso = int(np.bitwise_count(alone & dry).sum())
            wet_iso = iso - dry_iso
            nwet = int(np.bitwise_count(wet).sum())
            pdry = int(np.bitwise_count(wet & dry).sum())
            assert nwet == ref_wet, (t, k, name, 'nwet', nwet, ref_wet)
            assert pdry == ref_pair, (t, k, name, 'paired', pdry, ref_pair)
            vs = float(lib.tie_vs(len(aa), *ptr(aa, bb, X, o64)))
            Xb = (BM.T.dot(X) / counts_ok[:, None]).T
            cr, sp, er = bc.crps_fair_vec(Xb, obs)
            block = float(cr.mean())
            assert np.isfinite(vs) and np.isfinite(block)
            if percell:
                assert np.array_equal(np.sort(X, axis=1), Y64), (t, k, name, 'marginal')
                assert np.array_equal(np.bitwise_count(wet & dry).astype(np.int64), e64), (t, k, name, 'paired cell')
                assert np.array_equal((X > 0).sum(1), (Ys > 0).sum(1).astype(np.int64))
                checks['max_abs_margin'] = max(checks['max_abs_margin'],
                                               float(np.max(np.abs(np.sort(X, axis=1) - Y64))))
            rows.append(dict(round=k, t=t, date=IA.date_of(t), method=name,
                             iso_total=iso, iso_dry=dry_iso, iso_wet=wet_iso,
                             wet_total=nwet, paired_dry_total=pdry,
                             paired_wet_total=nwet - pdry, vs=vs, block=block))
            del X, wet, dry, alone, Xb, cr, sp, er
        del U, W
    if percell:
        del Y64, e64
    rec = dict(t=t, date=IA.date_of(t), settings_hash=C.HASH, checks=checks, rows=rows)
    C.write_json(f, rec)
    return ('done', t, round(time.time() - t0, 2))


def main():
    C.DEST.mkdir(exist_ok=True)
    C.DAYS_DIR.mkdir(exist_ok=True)
    print('settings hash', C.HASH, 'version', C.VERSION, flush=True)
    init_worker()
    print('day 0 ...', flush=True)
    r0 = process_day(0)
    print(r0, flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == '--day0':
        return
    if len(sys.argv) > 2 and sys.argv[1] == '--days':
        for t in [int(x) for x in sys.argv[2].split(',')]:
            print(process_day(t), flush=True)
        return
    start = time.time()
    todo = [t for t in range(C.NDAY) if t != 0 and not is_valid_cache(C.DAYS_DIR / ('%03d.json' % t))]
    print('todo', len(todo), 'workers', NPROC, flush=True)
    with ProcessPoolExecutor(NPROC, initializer=init_worker) as pool:
        for i, r in enumerate(pool.map(process_day, todo, chunksize=1), 1):
            if r[0] == 'done' and (i % 20 == 0 or i == len(todo)):
                el = time.time() - start
                print(i, '/', len(todo), r, 'elapsed %.1f min' % (el / 60), flush=True)
    print('ALL DONE %.1f min' % ((time.time() - start) / 60), flush=True)


if __name__ == '__main__':
    main()
