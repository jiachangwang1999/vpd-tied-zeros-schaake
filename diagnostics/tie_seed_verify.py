# -*- coding: utf-8 -*-
"""WorkBuddy 2026-12-22. Verification of the tie-breaking seed sensitivity run.

Run from the repository root after tie_seed_summarize.py:
    python diagnostics/tie_seed_verify.py
Writes verification.txt (and prints the same summary).
"""
import csv
import ctypes as ct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import tie_seed_common as C  # noqa: E402
from scipy.ndimage import convolve  # noqa: E402

LINES = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LINES.append(s)


def load_rows():
    rows = list(csv.DictReader((C.DEST / 'daily.csv').open(encoding='utf-8')))
    assert len(rows) == C.NDAY * len(C.ROUNDS) * len(C.METHODS), len(rows)
    for r in rows:
        for k in ('round', 't', 'iso_total', 'iso_dry', 'iso_wet', 'wet_total',
                  'paired_dry_total', 'paired_wet_total'):
            r[k] = int(r[k])
        for k in ('vs', 'block'):
            r[k] = float(r[k])
    return rows


def baseline_checks(rows):
    log('== 1. baseline k=0 versus formal published results ==')
    import config
    w = Path(config.WORK_DIR)
    by = {}
    for r in rows:
        if r['round'] == 0:
            by[(r['t'], r['method'])] = r
    # formal daily files
    daily = list(csv.DictReader((w / 'daily.csv').open(encoding='utf-8-sig')))
    lvs = list(csv.DictReader((w / 'local_vs/daily.csv').open(encoding='utf-8-sig')))
    name2 = {'RND': 'RND', 'NBR': 'NBR_shared', 'VPD': 'VPD'}
    fdate = [r['date'] for r in rows if r['round'] == 0 and r['method'] == 'RND']
    assert len(fdate) == 731 and len(set(fdate)) == 731
    max_iso = max_wet = max_block = max_vs = 0.0
    ncmp = 0
    fm = {(r['date'], r['method']): r for r in daily}
    lvm = {(r['date'], r['method']): r for r in lvs}
    for t in range(731):
        d = fdate[t]
        for m, fmeth in [('RND', 'RND'), ('NBR_shared', 'NBR'), ('VPD', 'VPD')]:
            r = by[(t, m)]
            fr = fm[(d, fmeth)]
            assert int(fr['iso']) == r['iso_total'], (t, m, fr['iso'], r['iso_total'])
            assert int(fr['wet']) == r['wet_total'], (t, m, fr['wet'], r['wet_total'])
            max_iso = max(max_iso, abs(r['iso_total'] - int(fr['iso'])))
            max_wet = max(max_wet, abs(r['wet_total'] - int(fr['wet'])))
            max_block = max(max_block, abs(r['block'] - float(fr['block'])))
            lr = lvm[(d, fmeth)]
            max_vs = max(max_vs, abs(r['vs'] - float(lr['amount'])))
            ncmp += 1
    assert max_iso == 0 and max_wet == 0
    assert max_block < 1e-12, max_block
    assert max_vs < 1e-12, max_vs
    log('per-day comparison: %d day-method pairs' % ncmp)
    log('  isolated counts max abs diff = %.0f (exact integers)' % max_iso)
    log('  wet counts max abs diff = %.0f (exact integers)' % max_wet)
    log('  block fair CRPS max abs diff = %.3e (tolerance 1e-12)' % max_block)
    log('  VS max abs diff = %.3e (tolerance 1e-12)' % max_vs)

    # published totals and Table 1 / Table 2
    t1 = list(csv.DictReader((w / 'per_field/table1.csv').open(encoding='utf-8-sig')))
    t2 = list(csv.DictReader((w / 'per_field/table2.csv').open(encoding='utf-8-sig')))
    v1 = {r['Template']: r for r in t1}
    v2 = {r['Metric']: r for r in t2}
    N = C.NFIELD
    for m, published in [('RND', 68772958), ('NBR_shared', 63038888), ('VPD', 26312263)]:
        got = sum(r['iso_total'] for r in rows if r['round'] == 0 and r['method'] == m)
        assert got == published, (m, got, published)
        log('  %-12s baseline isolated total = %d (formal %d, exact)' % (m, got, published))

    def agg(m):
        rr = [r for r in rows if r['round'] == 0 and r['method'] == m]
        iso = sum(r['iso_total'] for r in rr)
        iso_d = sum(r['iso_dry'] for r in rr)
        iso_w = sum(r['iso_wet'] for r in rr)
        wet = sum(r['wet_total'] for r in rr)
        pd = sum(r['paired_dry_total'] for r in rr)
        pw = sum(r['paired_wet_total'] for r in rr)
        return dict(iso=iso, iso_d=iso_d, iso_w=iso_w, wet=wet, pd=pd, pw=pw,
                    iso_d_pf=iso_d / N, iso_w_pf=iso_w / N, iso_pf=iso / N,
                    wet_pf=wet / N, pd_pf=pd / N, pw_pf=pw / N,
                    vs=float(np.mean([r['vs'] for r in rr])),
                    block=float(np.mean([r['block'] for r in rr])))
    a = {m: agg(m) for m in C.METHODS}
    # Table 1 Random
    r0 = a['RND']
    pairs1 = [('Dry', 'Wet forecasts per field', r0['pd_pf']),
              ('Wet', 'Wet forecasts per field', r0['pw_pf']),
              ('All', 'Wet forecasts per field', r0['wet_pf']),
              ('Dry', 'Isolated per field', r0['iso_d_pf']),
              ('Wet', 'Isolated per field', r0['iso_w_pf']),
              ('All', 'Isolated per field', r0['iso_pf']),
              ('Dry', 'Isolated share (%)', 100 * r0['iso_d'] / r0['iso']),
              ('Wet', 'Isolated share (%)', 100 * r0['iso_w'] / r0['iso']),
              ('All', 'Isolated share (%)', 100.0),
              ('Dry', 'Isolation rate (%)', 100 * r0['iso_d'] / r0['pd']),
              ('Wet', 'Isolation rate (%)', 100 * r0['iso_w'] / r0['pw']),
              ('All', 'Isolation rate (%)', 100 * r0['iso'] / r0['wet'])]
    mx1 = 0.0
    for tp, col, val in pairs1:
        d = abs(val - float(v1[tp][col]))
        mx1 = max(mx1, d)
    assert mx1 < 1e-9, mx1
    ratio = (100 * r0['iso_d'] / r0['pd']) / (100 * r0['iso_w'] / r0['pw'])
    log('  Table 1 (Random) max abs diff = %.3e (tolerance 1e-9)' % mx1)
    log('  Random isolation rates: dry templates %.4f%%, wet templates %.4f%%, ratio %.2f'
        % (100 * r0['iso_d'] / r0['pd'], 100 * r0['iso_w'] / r0['pw'], ratio))
    # Table 2
    rowmap = [('Isolated wet cells per field - dry templates', 'iso_d_pf'),
              ('Isolated wet cells per field - wet templates', 'iso_w_pf'),
              ('Isolated wet cells per field - total', 'iso_pf'),
              ('Variogram score (mm)', 'vs'),
              ('Block fair CRPS (mm)', 'block')]
    namecol = {'RND': 'Random', 'NBR_shared': 'Neighboring rainfall', 'VPD': 'VPD'}
    mt = 0.0
    for lab, key in rowmap:
        for m, cname in namecol.items():
            d = abs(a[m][key] - float(v2[lab][cname]))
            mt = max(mt, d)
            if key in ('vs', 'block'):
                assert d < 1e-12, (m, key, d)
            else:
                assert d < 1e-9, (m, key, d)
        for m in ('NBR_shared', 'VPD'):
            imp = 100 * (a['RND'][key] - a[m][key]) / a['RND'][key]
            d = abs(imp - (-float(v2[lab][namecol[m] + ' change (%)'])))
            mt = max(mt, d)
            assert d < 1e-9, (m, key, 'imp', d)
    log('  Table 2 (RND/NBR_shared/VPD raw and improvement) max abs diff = %.3e' % mt)
    log('  baseline table values: RND iso=%.6f vs=%.9f block=%.9f | NBR_shared iso=%.6f vs=%.9f block=%.9f | VPD iso=%.6f vs=%.9f block=%.9f'
        % (a['RND']['iso_pf'], a['RND']['vs'], a['RND']['block'],
           a['NBR_shared']['iso_pf'], a['NBR_shared']['vs'], a['NBR_shared']['block'],
           a['VPD']['iso_pf'], a['VPD']['vs'], a['VPD']['block']))
    return a


def _setup_lib():
    import config  # noqa: F401
    lib = ct.CDLL(str(C.DLL))
    lib.tie_base.restype = ct.c_int
    lib.tie_base.argtypes = [ct.c_int] + [ct.c_void_p] * 6
    lib.tie_arm.restype = ct.c_int
    lib.tie_arm.argtypes = [ct.c_int] + [ct.c_void_p] * 12 + [ct.c_int] + [ct.c_void_p] * 3
    lib.tie_iso.restype = None
    lib.tie_iso.argtypes = [ct.c_int] + [ct.c_void_p] * 3
    lib.tie_vs.restype = ct.c_double
    lib.tie_vs.argtypes = [ct.c_int] + [ct.c_void_p] * 4
    return lib


def _pt(*xs):
    return [x.ctypes.data_as(ct.c_void_p) for x in xs]


def synthetic_checks():
    log('== 2. synthetic ordering checks ==')
    lib = _setup_lib()
    n = 4
    rng = np.random.default_rng(20261222)
    U0 = np.ascontiguousarray(rng.random((50, n)))
    U = np.ascontiguousarray(rng.random((50, n)))
    W = np.ascontiguousarray(rng.random((50, n)))
    # make sure W reverses the U order inside cell 0's S==0 group
    W[:, 0] = 1.0 - U[:, 0]
    T = np.zeros((50, n), np.float32)
    S = np.zeros((50, n), np.float64)
    V = np.zeros((50, n), np.float32)
    Ys = np.zeros((n, 50), np.float32)
    dry_sets = [list(range(0, 8)), list(range(0, 6)), [0, 1, 2, 3], []]
    for i in range(n):
        for j in range(50):
            if j in dry_sets[i]:
                T[j, i] = 0.0
            else:
                T[j, i] = 0.1 * (j + 1)
        c = [2, 2, 1, 4][i]  # zeros in calibrated sample
        Ys[i, c:] = np.arange(1, 51 - c, dtype=np.float32)
    # cell 0: mixed dry S==0 (0,2,4,6) and S>0 (1,3,5,7); cell 1 all dry S>0;
    # cell 2 one dry S==0 (0) and three S>0; cell 3 no dry.
    S[0, 0] = S[2, 0] = S[4, 0] = S[6, 0] = 0.0
    S[1, 0], S[3, 0], S[5, 0], S[7, 0] = 0.3, 0.1, 0.5, 0.2
    for j in range(6):
        S[j, 1] = 0.2 + 0.1 * j
    S[0, 2] = 0.0
    for j in (1, 2, 3):
        S[j, 2] = 0.4 + 0.1 * j
    nt = np.ascontiguousarray((T == 0).sum(0), 'u1')
    c_arr = np.ascontiguousarray((Ys == 0).sum(1), 'u1')
    e_arr = np.maximum(nt.astype(np.int16) - c_arr.astype(np.int16), 0).astype('u1')
    baseX = np.empty((n, 50), 'f8')
    bw = np.empty(n, 'u8')
    bd = np.empty(n, 'u8')
    assert lib.tie_base(n, *_pt(T, U0, Ys, baseX, bw, bd)) == 0
    Xs = {}
    for arm in range(4):
        X = np.empty((n, 50), 'f8')
        wet = np.empty(n, 'u8')
        dry = np.empty(n, 'u8')
        rc = lib.tie_arm(n, *_pt(T, V, S, U, W, Ys, nt, c_arr, e_arr, baseX, bw, bd),
                         arm, *_pt(X, wet, dry))
        assert rc == 0
        Xs[arm] = (X, wet, dry)
    # (a) all dry S>0 (cell 1): shared and independent are identical
    assert np.array_equal(Xs[1][0][1], Xs[2][0][1])
    assert Xs[1][1][1] == Xs[2][1][1]
    log('cell 1 (all dry S>0): NBR_shared == NBR_independent exactly')
    # (b) single S==0 member (cell 2): identical dry assignment
    assert np.array_equal(Xs[1][0][2], Xs[2][0][2])
    assert Xs[1][1][2] == Xs[2][1][2]
    log('cell 2 (one dry member with S==0): NBR_shared == NBR_independent exactly')
    # (c) mixed cell 0: S>0 dry members keep the same values; S==0 members change
    dry0 = np.flatnonzero(T[:, 0] == 0)
    s0 = [j for j in dry0 if S[j, 0] == 0.0]
    sp = [j for j in dry0 if S[j, 0] > 0.0]
    xs = Xs[1][0][0]
    xi = Xs[2][0][0]
    for j in sp:
        assert xs[j] == xi[j], ('positive S dry changed', j, xs[j], xi[j])
    changed = [j for j in s0 if xs[j] != xi[j]]
    assert changed, 'expected S==0 group to change under W'
    # expected top-e dry of independent: S==0 by W ascending first, then S>0 by S+1e-9U
    e0 = int(e_arr[0]); c0 = int(c_arr[0])
    exp_order = sorted(s0, key=lambda j: W[j, 0]) + sorted(sp, key=lambda j: S[j, 0] + 1e-9 * U[j, 0])
    expX = np.zeros(50)
    for l in range(e0):
        expX[exp_order[len(dry0) - e0 + l]] = float(Ys[0, c0 + l])
    assert np.array_equal(xi[[j for j in range(50) if T[j, 0] == 0]], expX[[j for j in range(50) if T[j, 0] == 0]])
    log('cell 0 (mixed S==0/S>0): S>0 dry members unchanged; S==0 order follows W; %d S==0 members differ from shared' % len(changed))
    # (d) wet-template members unchanged across all arms and across W
    wet_m = np.flatnonzero(T[:, 0] > 0)
    for arm in range(1, 4):
        assert np.array_equal(Xs[arm][0][0][wet_m], Xs[0][0][0][wet_m])
    log('cell 0 wet-template (T>0) values identical across all four arms')
    # (e) margins preserved and paired counts equal invariant
    for arm in range(4):
        X, wet, dry = Xs[arm]
        assert np.array_equal(np.sort(X, axis=1), Ys.astype(np.float64))
        for i in range(n):
            assert int(np.bitwise_count(wet[i] & dry[i])) == int(e_arr[i])
            assert int(np.bitwise_count(wet[i])) == int(50 - int(c_arr[i]))
    log('synthetic margins and paired counts preserved for all arms')


def real_spot_checks():
    log('== 3. independent NumPy recomputation on real days ==')
    import isolated_cells as IA
    import template_sampling as TS
    lib = _setup_lib()
    N = IA.N
    H, W = IA.H, IA.W
    LID = IA.LID
    nb = np.zeros((N, 8), np.int32)
    # rebuild neighbour table exactly as local_vs does (land cells only, pad -1)
    idx = np.full(H * W, -1, 'i4')
    idx[LID] = np.arange(N)
    g = np.pad(idx.reshape(H, W), 1, constant_values=-1)
    nb = np.ascontiguousarray(np.stack([g[i:i + H, j:j + W].ravel()[LID]
                                        for i in range(3) for j in range(3)
                                        if (i, j) != (1, 1)], 1), 'i4')
    ids = np.arange(N, dtype='i4')
    # formal DLL for iso/vs only (baseline-verified comparison targets)
    import local_vs as lv
    aa, bb = [np.ascontiguousarray(v, 'i4') for v in (lv.a, lv.b)]
    cached = {}
    for r in csv.DictReader((C.DEST / 'daily.csv').open()):
        cached[(int(r['round']), int(r['t']), r['method'])] = r

    spot = [(0, 0), (0, 5), (168, 3), (730, 10)]
    day_cache = {}
    changed_example = None
    max_dx = 0.0
    for t, kround in spot:
        if t not in day_cache:
            _, o, _, y = IA.calibrated_day(t)
            Ys = np.ascontiguousarray(np.sort(np.asarray(y, 'f4'), axis=0).T)
            T, V = TS.templates(t)
            T = np.ascontiguousarray(T, 'f4'); V = np.ascontiguousarray(V, 'f4')
            U0 = np.ascontiguousarray(TS.jitter(t, N), 'f8')
            # explicit numpy neighbour sum in the same neighbour order
            S = np.zeros((50, N), np.float64)
            for m in range(50):
                G = np.zeros(H * W, np.float64)
                G[LID] = T[m]
                G = G.reshape(H, W)
                P = np.zeros((H + 2, W + 2), np.float64)
                P[1:-1, 1:-1] = G
                acc = np.zeros((H, W), np.float64)
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        acc += P[1 + di:1 + di + H, 1 + dj:1 + dj + W]
                S[m] = acc.ravel()[LID]
            day_cache[t] = (o, Ys, T, V, U0, S)
        o, Ys, T, V, U0, S = day_cache[t]
        U = U0 if kround == 0 else np.ascontiguousarray(C.draw(kround, t, 0))
        Wr = np.ascontiguousarray(C.draw(kround, t, 1))
        baseX = np.empty((N, 50), 'f8'); bw = np.empty(N, 'u8'); bd = np.empty(N, 'u8')
        assert lib.tie_base(N, *_pt(T, U0, Ys, baseX, bw, bd)) == 0
        nt = np.ascontiguousarray((T == 0).sum(0), 'u1')
        c_arr = np.ascontiguousarray((Ys == 0).sum(1), 'u1')
        e_arr = np.maximum(nt.astype(np.int16) - c_arr.astype(np.int16), 0).astype('u1')
        o64 = np.ascontiguousarray(o, 'f8')
        X_by_arm = {}
        for arm, name in enumerate(C.METHODS):
            X = np.empty((N, 50), 'f8'); wet = np.empty(N, 'u8'); dry = np.empty(N, 'u8')
            rc = lib.tie_arm(N, *_pt(T, V, S, U, Wr, Ys, nt, c_arr, e_arr, baseX, bw, bd),
                             arm, *_pt(X, wet, dry))
            assert rc == 0
            X_by_arm[arm] = (X, wet, dry)
            # independent NumPy ordering: class 0 dry, 1 wet; key per arm
            cls = (T > 0).astype(np.int8)
            key = np.empty((50, N), np.float64)
            s = S
            if arm == 0:
                kd = 1e-9 * U
                tb = U
            elif arm == 1:
                kd = s + 1e-9 * U
                tb = U
            elif arm == 2:
                kd = np.where(s == 0.0, 1e-9 * Wr, s + 1e-9 * U)
                tb = np.where(s == 0.0, Wr, U)
            else:
                kd = -V.astype(np.float64) + 1e-9 * U
                tb = U
            key = np.where(cls == 0, kd, T.astype(np.float64) + 1e-9 * U0)
            # exact double ties: dry members preserve the jitter-stream order of
            # the formal two-stage stable sort; wet members keep member order
            tb_mat = np.where(cls == 0, tb, np.arange(50, dtype=np.float64)[:, None] + 0.0)
            order = np.lexsort((tb_mat, key, cls), axis=0)
            Xr = np.zeros((N, 50), np.float64)
            wbits = np.zeros(N, np.uint64)
            rows = np.arange(N)
            for rnk in range(50):
                sel = rnk >= c_arr
                mem = order[rnk, sel]
                Xr[rows[sel], mem] = Ys[sel, rnk]
                wbits[rows[sel]] |= (np.uint64(1) << mem.astype(np.uint64))
            dx = float(np.max(np.abs(X - Xr)))
            max_dx = max(max_dx, dx)
            assert dx == 0.0, (t, kround, name, dx)
            assert np.array_equal(wet, wbits), (t, kround, name, 'wet mask')
            cr = cached[(kround, t, name)]
            alone = np.empty(N, 'u8')
            lib.tie_iso(N, *_pt(nb, wet, alone))
            iso = int(np.bitwise_count(alone).sum())
            dry_iso = int(np.bitwise_count(alone & dry).sum())
            assert iso == int(cr['iso_total']) and dry_iso == int(cr['iso_dry'])
            vs = float(lib.tie_vs(len(aa), *_pt(aa, bb, X, o64)))
            assert abs(vs - float(cr['vs'])) < 1e-12
            log('  day %d round %d %-15s: NumPy x == DLL x (max|dx|=%.0f); iso=%d dry_iso=%d vs match'
                % (t, kround, name, dx, iso, dry_iso))
        if (t, kround) == (0, 0):
            Xs = X_by_arm[1][0]; Xi = X_by_arm[2][0]
            nc = int(np.sum(Xs != Xi))
            changed_example = nc
            assert nc > 0
            log('  real day 0 round 0: NBR_shared vs NBR_independent differ at %d member-cell entries' % nc)
    log('spot-day max |DLL - NumPy| = %.1f' % max_dx)


def completeness_checks(rows):
    log('== 4. completeness and aggregated consistency ==')
    for k in C.ROUNDS:
        rr = [r for r in rows if r['round'] == k]
        assert len(rr) == C.NDAY * len(C.METHODS)
        for m in C.METHODS:
            rm = [r for r in rr if r['method'] == m]
            assert len(rm) == C.NDAY and len({r['t'] for r in rm}) == C.NDAY
            assert len({r['date'] for r in rm}) == C.NDAY
            assert all(r['iso_dry'] + r['iso_wet'] == r['iso_total'] for r in rm)
            assert all(r['paired_dry_total'] + r['paired_wet_total'] == r['wet_total'] for r in rm)
    log('daily.csv: 11 rounds x 4 methods x 731 unique dates; component sums exact')
    # round-level invariant: wet and paired totals equal across arms within a round
    for k in C.ROUNDS:
        for key in ('wet_total', 'paired_dry_total'):
            vals = {m: sum(r[key] for r in rows if r['round'] == k and r['method'] == m)
                    for m in C.METHODS}
            assert len(set(vals.values())) == 1, (k, key, vals)
    log('per round, total wet forecasts and wet-forecast-with-dry-template counts equal across arms')
    # per-cell invariant checks recorded on PERCELL days
    for t in (0, 168, 365, 730):
        d = C.read_json(C.DAYS_DIR / ('%03d.json' % t))
        assert d['checks']['percell'] and d['checks']['max_abs_margin'] == 0.0
    log('PERCELL days 0,168,365,730: per-cell margins and paired counts preserved for all 11 rounds x 4 arms')
    # no cached day contains stale or duplicate rounds/methods
    for t in range(C.NDAY):
        d = C.read_json(C.DAYS_DIR / ('%03d.json' % t))
        keys = [(r['round'], r['method']) for r in d['rows']]
        assert len(keys) == len(set(keys)) == 44
    log('day cache: 731 files, each with 44 unique (round, method) rows')


def main():
    rows = load_rows()
    baseline_checks(rows)
    synthetic_checks()
    real_spot_checks()
    completeness_checks(rows)
    log('ALL TIE-SEED CHECKS PASSED')
    (C.DEST / 'verification.txt').write_text('\n'.join(LINES) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
