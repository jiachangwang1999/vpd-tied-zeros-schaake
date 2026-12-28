# -*- coding: utf-8 -*-
"""Acceptance checks for the 2026-12-21 seasonal +/-7-day template sampling.

Run from the package root:
    python diagnostics/verify_sampling.py

The checks are independent of the production code paths wherever possible:
the date table is rebuilt from pdat_KK.npy and the historical calendar,
template rows are compared with the raw AWAP netCDF rainfall and with the
AWND/AWRA-L deficit recomputed from the input arrays, and the three orderings
are rebuilt with NumPy and compared with the production daily table.
"""
import csv
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import netCDF4 as nc4
import numpy as np
from scipy.ndimage import convolve

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import config  # noqa: E402
import isolated_cells as IA  # noqa: E402
import template_sampling as TS  # noqa: E402
from vpd_methods import deficit  # noqa: E402

WORK = Path(config.WORK_DIR)
PROD = Path(config.PROD_DIR)


def full_calendar():
    d0, d1 = dt.date(1991, 1, 1), dt.date(2023, 12, 31)
    out = []
    for i in range((d1 - d0).days + 1):
        d = d0 + dt.timedelta(days=i)
        out.append((d.year * 10000 + d.month * 100 + d.day, d.month, d.day))
    return out


def window_md(d):
    return {((d + dt.timedelta(days=o)).month, (d + dt.timedelta(days=o)).day)
            for o in range(-7, 8)}


def check_dates():
    tab = TS.load_table()
    meta = tab['meta']
    assert meta['version'] == TS.VERSION == 'window7_v1'
    assert meta['seed'] == 1234 and meta['seed_offset'] == 777
    assert meta['half_window'] == 7 and meta['nmem'] == 50 and meta['nday'] == 731
    assert meta['eval_start'] == '2024-01-01' and meta['eval_end'] == '2025-12-31'
    assert meta['hist_start'] == '1991-01-01' and meta['hist_end'] == '2023-12-31'
    dates, rows, ncand = tab['dates'], tab['rows'], tab['n_candidates']
    assert dates.shape == rows.shape == (731, 50)
    assert ncand.shape == (731,)
    cal = full_calendar()
    cal_int = np.array([x[0] for x in cal], np.int32)
    cal_md = np.array([(x[1], x[2]) for x in cal], np.int32)
    n470 = 0
    for t in range(731):
        d = dt.date(2024, 1, 1) + dt.timedelta(days=t)
        md = window_md(d)
        mask = np.array([tuple(x) in md for x in cal_md])
        cand = np.flatnonzero(mask)
        assert int(ncand[t]) == cand.size, (t, ncand[t], cand.size)
        if (2, 29) in md:
            assert cand.size == 470
            n470 += 1
        else:
            assert cand.size == 495, (t, cand.size)
        if d.weekday() >= 0 and False:
            pass
        # 50 distinct dates, all eligible, sorted pool is candidate order
        sel = rows[t]
        assert len(np.unique(sel)) == 50
        assert np.all(np.isin(sel, cand))
        assert np.all(np.diff(cal_int[cand]) > 0)
        assert np.array_equal(dates[t], cal_int[sel])
        assert np.all((dates[t] >= 19910101) & (dates[t] <= 20231231))
        for v in dates[t]:
            m, dd = (int(v) // 100) % 100, int(v) % 100
            assert (m, dd) in md, (t, v)
        # exact reproducibility of the draw (ordered)
        rng = np.random.default_rng(1234 + t + 777)
        pick = rng.choice(cand.size, size=50, replace=False)
        assert np.array_equal(sel, cand[pick]), t
    assert n470 == 15, n470  # 2024-02-22 .. 2024-03-07
    # explicit handoff examples
    def mdset(t):
        d = dt.date(2024, 1, 1) + dt.timedelta(days=t)
        w = [d + dt.timedelta(days=o) for o in range(-7, 8)]
        return (w[0], w[-1])
    assert mdset(425) == (dt.date(2025, 2, 22), dt.date(2025, 3, 8))  # 2025-03-01
    assert mdset(60) == (dt.date(2024, 2, 23), dt.date(2024, 3, 8))    # 2024-03-01
    assert mdset(59) == (dt.date(2024, 2, 22), dt.date(2024, 3, 7))    # 2024-02-29
    assert mdset(0) == (dt.date(2023, 12, 25), dt.date(2024, 1, 8))    # 2024-01-01
    # leap-day windows only draw 29 Feb from leap years
    for t in range(731):
        d = dt.date(2024, 1, 1) + dt.timedelta(days=t)
        if (2, 29) in window_md(d):
            feb29 = dates[t][(dates[t] % 10000) == 229]
            for v in feb29:
                y = int(v) // 10000
                assert (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)), (t, v)
    # cross-month and cross-year examples present in a draw
    t = 0
    md = window_md(dt.date(2024, 1, 1))
    months = {(int(v) // 100) % 100 for v in dates[t]}
    assert months <= {12, 1}
    # all three orderings use the same table by construction; verify the
    # formal daily table has one wet count per date (property of shared draw)
    rows_daily = list(csv.DictReader((PROD / 'daily.csv').open()))
    by_date = {}
    for r in rows_daily:
        by_date.setdefault(r['date'], set()).add(int(r['wet']))
    assert len(by_date) == 731 and all(len(v) == 1 for v in by_date.values())
    print('dates: 731 days x 50 unique eligible historical dates, '
          'n_candidates 495 (%d days) / 470 (%d leap-window days)' % (731 - n470, n470))


def check_templates_spot():
    cal = TS._calendar()
    pdir = TS.pool_dir()
    extra = Path(config.EXTRA_DIR)
    pts = [(0, 0), (59, None), (168, 0), (425, 0), (730, 0)]
    ds = nc4.Dataset(config.OBS_FILE)
    rain = ds.variables['rainfall']
    tm = np.load(extra / 'tmax_19910101_20231231.npy', mmap_mode='r')
    tn = np.load(extra / 'tmin_19910101_20231231.npy', mmap_mode='r')
    v9 = np.load(extra / 'vprp9am_19910101_20231231.npy', mmap_mode='r')
    v15 = np.load(Path(os.environ.get('VPD_15_DIR') or config.EXTRA_DIR) / 'vprp3pm_19910101_20231231.npy',
                  mmap_mode='r')
    checked = 0
    for t, m in pts:
        T, V = TS.templates(t)
        dts = TS.sample_dates(t)
        if m is None:
            hit = np.flatnonzero((dts % 10000) == 229)
            assert hit.size > 0, t
            m = int(hit[0])
        for mm in ({m} | {0}):
            v = int(dts[mm])
            gr = int(np.flatnonzero(cal['dates'] == v)[0])
            k = int(cal['month'][gr])
            loc = int(cal['row'][gr])
            Prow = np.load(pdir / ('pool_%02d.npy' % k), mmap_mode='r')[loc]
            Vrow = np.load(pdir / ('vpdp_%02d.npy' % k), mmap_mode='r')[loc]
            assert np.array_equal(T[mm], Prow) and np.array_equal(V[mm], Vrow)
            idx = (dt.date(v // 10000, (v // 100) % 100, v % 100)
                   - dt.date(1991, 1, 1)).days
            Rraw = np.asarray(rain[idx], np.float32)
            assert np.array_equal(Prow, Rraw), (t, mm, v)
            calc = deficit(np.asarray(tm[gr - 1], np.float32),
                           np.asarray(tn[gr], np.float32),
                           np.asarray(v9[gr - 1], np.float32),
                           np.asarray(v15[gr - 1], np.float32), 'awra')
            assert np.array_equal(calc, Vrow), (t, mm, v)
            checked += 1
    ds.close()
    print('templates: %d sampled historical rows match raw AWAP rainfall and '
          'recomputed AWRA-L VPD exactly' % checked)


def order_day(t):
    k, o, _, y = IA.calibrated_day(t)
    N = IA.N
    ys = np.sort(y.astype('f4'), axis=0)
    T, V = TS.templates(t)
    T = T.astype(np.float64)
    V = V.astype(np.float64)
    rnd = TS.jitter(t, N)
    base = np.argsort(np.where(T > 0, T, 0.0) + rnd * 1e-9, axis=0, kind='stable')
    ns = np.empty_like(T)
    for j in range(50):
        g = np.zeros(IA.H * IA.W)
        g[IA.LID] = T[j]
        ns[j] = convolve(g.reshape(IA.H, IA.W), np.ones((3, 3)), mode='constant').ravel()[IA.LID] - T[j]
    w = (ys > 0).sum(0)
    nt = (T == 0).sum(0)
    c0 = (ys == 0).sum(0)
    ident = np.maximum(0, nt - c0)
    assert np.array_equal(nt - c0, nt - (50 - w))
    out = {}
    for name, q in [('RND', None), ('NBR', ns), ('VPD', -V)]:
        orders = base.copy()
        if q is not None:
            for ntv in range(1, 51):
                cols = np.flatnonzero((nt == ntv) & (nt > 50 - w))
                if cols.size == 0:
                    continue
                sub = base[:ntv][:, cols]
                u = q[:, cols] + rnd[:, cols] * 1e-9
                U = np.take_along_axis(u, sub, axis=0)
                srt = np.argsort(U, axis=0, kind='stable')
                orders[:ntv, cols] = np.take_along_axis(sub, srt, axis=0)
        A = np.empty((50, N), np.float64)
        A[orders, np.arange(N)[None, :]] = ys
        assert np.array_equal(np.sort(A, axis=0), ys), (t, name)
        assert np.array_equal((A > 0).sum(0), (ys > 0).sum(0))
        paired = (A > 0) & (T == 0)
        assert np.array_equal(paired.sum(0), ident), (t, name)
        # national isolated wet cells, computed on the full 0.05 deg grid
        iso_total = 0
        for mm in range(50):
            g = np.zeros(IA.H * IA.W, bool)
            g[IA.LID] = A[mm] > 0
            g = g.reshape(IA.H, IA.W)
            cnt = convolve(g.astype(np.uint8), np.ones((3, 3), np.uint8),
                           mode='constant', cval=0)
            iso_total += int((g & (cnt == 1)).sum())
        out[name] = dict(wet=int((A > 0).sum()), iso=iso_total,
                         nov0=int(paired.sum()), ident=int(ident.sum()))
    return out


def check_orderings():
    rows = list(csv.DictReader((PROD / 'daily.csv').open()))
    days = [0, 153, 168, 453, 730]
    for t in days:
        res = order_day(t)
        d = TS.eval_date(t).isoformat()
        for j, name in enumerate(['RND', 'NBR', 'VPD']):
            r = rows[3 * t + j]
            assert r['date'] == d and r['method'] == name
            assert res[name]['wet'] == int(r['wet']), (t, name, res[name], r)
            assert res[name]['iso'] == int(r['iso']), (t, name, res[name], r)
        assert res['RND']['nov0'] == res['NBR']['nov0'] == res['VPD']['nov0']
        # identity with production classification for the day
        recs = json.loads((WORK / 'over_zeroed_contingency.json').read_text())['per_day'][t]
        for key, name in zip(['rnd', 'trc', 'vpd'], ['RND', 'NBR', 'VPD']):
            assert recs[key]['nov0'] == res[name]['nov0'], (t, key)
        print('orderings day %d (%s): multiset preserved; nov0=%d; iso %s' %
              (t, d, res['RND']['nov0'], res['RND']['iso']))
    # single day in a fresh process equals table
    code = ('import sys;sys.path.insert(0,%r);import config,template_sampling as TS;'
            'print(TS.sample_dates(168).tolist())' % str(PKG))
    out = subprocess.check_output([sys.executable, '-c', code], text=True).strip()
    assert json.loads(out) == TS.sample_dates(168).tolist()
    print('single-day subprocess equals saved table')


def check_tables():
    work = WORK
    ov = json.loads((work / 'over_zeroed_contingency.json').read_text())['per_day']
    assert len(ov) == 731
    arms = ['rnd', 'trc', 'vpd']
    codes = ['RND', 'NBR', 'VPD']
    for r in ov:
        for k in ['nwet0', 'nov0']:
            assert len({r[m][k] for m in arms}) == 1
        for m in arms:
            assert 0 <= r[m]['niso0_ov'] <= r[m]['nov0']
            assert 0 <= r[m]['niso0_ov'] <= r[m]['niso0']
    n = 731 * 50
    total = lambda k: [sum(r[m][k] for r in ov) for m in arms]
    wet, dry = total('nwet0')[0], total('nov0')[0]
    alliso, di = total('niso0'), total('niso0_ov')
    wi = [a - b for a, b in zip(alliso, di)]
    daily = list(csv.DictReader((work / 'daily.csv').open()))
    assert len(daily) == 2193
    summ = {r['method']: r for r in csv.DictReader((work / 'summary.csv').open())}
    vs = {r['method']: float(r['mean_vs']) for r in
          csv.DictReader((work / 'local_vs/summary.csv').open())
          if r['period'] == 'All' and r['score'] == 'amount'}
    for j, m in enumerate(codes):
        assert alliso[j] == int(summ[m]['iso'])
        blk = np.mean([float(r['block']) for r in daily if r['method'] == m])
        assert abs(blk - float(summ[m]['block'])) < 1e-10
    t1 = list(csv.DictReader((work / 'per_field/table1.csv').open(encoding='utf-8-sig')))
    t2 = list(csv.DictReader((work / 'per_field/table2.csv').open(encoding='utf-8-sig')))
    # table 1: dry + wet = all; rates
    vals = {r['Template']: r for r in t1}
    assert abs(float(vals['Dry']['Wet forecasts per field']) +
               float(vals['Wet']['Wet forecasts per field']) -
               float(vals['All']['Wet forecasts per field'])) < 1e-9
    assert abs(dry / n - float(vals['Dry']['Wet forecasts per field'])) < 1e-9
    assert abs((wet - dry) / n - float(vals['Wet']['Wet forecasts per field'])) < 1e-9
    assert abs(wi[0] / n - float(vals['Wet']['Isolated per field'])) < 1e-9
    assert abs(100 * di[0] / alliso[0] - float(vals['Dry']['Isolated share (%)'])) < 1e-6
    assert abs(100 * wi[0] / alliso[0] - float(vals['Wet']['Isolated share (%)'])) < 1e-6
    assert abs(100 * alliso[0] / wet - float(vals['All']['Isolation rate (%)'])) < 1e-6
    assert abs(100 * di[0] / dry - float(vals['Dry']['Isolation rate (%)'])) < 1e-6
    assert abs(100 * wi[0] / (wet - dry) - float(vals['Wet']['Isolation rate (%)'])) < 1e-6
    # table 2: total and components, VS and block columns
    v = {r['Metric']: r for r in t2}
    names = ['Random', 'Neighboring rainfall', 'VPD']
    row = v['Isolated wet cells per field - dry templates']
    for j, nm in enumerate(names):
        assert abs(di[j] / n - float(row[nm])) < 1e-9
    row = v['Isolated wet cells per field - total']
    for j, nm in enumerate(names):
        assert abs(alliso[j] / n - float(row[nm])) < 1e-9
    row = v['Variogram score (mm)']
    for j, nm in enumerate(names):
        assert abs(vs[codes[j]] - float(row[nm])) < 1e-12
    row = v['Block fair CRPS (mm)']
    for j, nm in enumerate(names):
        assert abs(float(summ[codes[j]]['block']) - float(row[nm])) < 1e-12
    print('tables: denominators 731 x 50 = %d; all sums consistent' % n)


def main():
    check_dates()
    check_templates_spot()
    check_orderings()
    check_tables()
    print('ALL SAMPLING CHECKS PASSED')


if __name__ == '__main__':
    main()
