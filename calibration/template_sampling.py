# -*- coding: utf-8 -*-
"""Canonical Schaake-shuffle template-date sampling: seasonal +/-7-day window.

Every evaluation day d (2024-01-01 .. 2025-12-31, 731 days, single 24 h
valid time, dates unchanged) uses the 15 calendar month-days of d-7 .. d+7
computed on the target year's real calendar.  A historical date h of
1991-01-01 .. 2023-12-31 is eligible when its month-day belongs to that set
and it has complete paired rainfall/VPD data in the monthly template pool.
Eligible dates from all years are merged, sorted by their real historical
date, and 50 distinct dates are drawn without replacement using

    numpy.random.default_rng(SEED + t + 777).choice(n_candidates, 50,
                                                    replace=False)

where SEED = 1234 and t is the zero-based evaluation-day index.  The draw
order is the member order (member 0 is the first drawn date).  The same 50
dates and member order are used for all 278,827 land cells and all three
orderings (Random, Neighboring rainfall, VPD).

Target windows that include 29 February draw from the historical leap years
only; non-leap years contribute no substitute day.  The candidate count is
therefore not constant (495 normally, 470 when 29 February is in the
window: 14 month-days x 33 years + 29 February in 8 leap years) and is
stored per day.

The tie-breaking jitter stream of the Random ordering is unchanged:
numpy.random.default_rng(12345 + t).random((50, N)).  It is never shared with
the template-date draw, and loading cached dates/templates cannot alter it.

Only the template-date rule changed in 2026-12-21.  The monthly pool files
(pool_KK / vpdp_KK / pdat_KK) and the SCC sampling are untouched.  The saved
table work/template_dates_window7_v1.npz is the single source for every
analysis, figure and verification script.
"""
import datetime as dt
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

VERSION = 'window7_v1'
SEED = 1234
SEED_OFFSET = 777
JITTER_SEED = 12345
HALF_WINDOW = 7
NMEM = 50
NDAY = 731
EVAL_START = dt.date(2024, 1, 1)
HIST_START = dt.date(1991, 1, 1)
HIST_END = dt.date(2023, 12, 31)
TABLE_NAME = 'template_dates_window7_v1.npz'
# The table is kept in work/ so that every script shares one table.
TABLE_PATH = os.environ.get(
    'VPD_TEMPLATE_TABLE') or os.path.join(config.WORK_DIR, TABLE_NAME)

_CAL = {}
_TABLE = {}


def eval_date(t):
    """Calendar date of zero-based evaluation index t (0..730)."""
    return EVAL_START + dt.timedelta(days=int(t))


def date_int(d):
    return d.year * 10000 + d.month * 100 + d.day


def pool_dir():
    """Directory holding pool_KK.npy, vpdp_KK.npy and pdat_KK.npy."""
    candidates = [config.TEMPLATE_DIR]
    for c in candidates:
        c = Path(c)
        if (c / 'pool_01.npy').is_file() and (c / 'vpdp_01.npy').is_file() \
                and (c / 'pdat_01.npy').is_file():
            return c
    raise FileNotFoundError('template pool with pool/vpdp/pdat files not found')


def _calendar(pdir=None):
    """Concatenated chronological history: dates (12053,), month, row-in-month."""
    pdir = Path(pdir) if pdir is not None else pool_dir()
    key = str(pdir)
    if key in _CAL:
        return _CAL[key]
    pdat = [np.asarray(np.load(pdir / ('pdat_%02d.npy' % k)), np.int32)
            for k in range(1, 13)]
    for k, p in enumerate(pdat, 1):
        if p.ndim != 1 or p.size == 0:
            raise ValueError('bad pdat for month %d' % k)
        if np.any(np.diff(p) <= 0):
            raise ValueError('pdat not strictly increasing in month %d' % k)
        if np.any(((p // 100) % 100) != k):
            raise ValueError('pdat month mismatch in month %d' % k)
    allp = np.concatenate(pdat)
    order = np.argsort(allp, kind='stable')
    dates = allp[order].astype(np.int32)
    d0 = dt.date(int(dates[0]) // 10000, (int(dates[0]) // 100) % 100, int(dates[0]) % 100)
    d1 = dt.date(int(dates[-1]) // 10000, (int(dates[-1]) // 100) % 100, int(dates[-1]) % 100)
    if d0 != HIST_START or d1 != HIST_END:
        raise ValueError('history span %s..%s differs from 1991-01-01..2023-12-31' % (d0, d1))
    if dates.size != (HIST_END - HIST_START).days + 1:
        raise ValueError('history has %d days, expected %d' % (dates.size, (HIST_END - HIST_START).days + 1))
    full = np.array([date_int(HIST_START + dt.timedelta(days=i)) for i in range(dates.size)],
                    np.int32)
    if not np.array_equal(dates, full):
        raise ValueError('history dates have gaps or duplicates')
    dt_dates = [dt.date(int(x) // 10000, (int(x) // 100) % 100, int(x) % 100) for x in dates]
    months = np.array([d.month for d in dt_dates], np.int8)
    days = np.array([d.day for d in dt_dates], np.int8)
    # row of each chronological day inside its own monthly file
    row = np.empty(dates.size, np.int32)
    for k in range(1, 13):
        sel = np.flatnonzero(months == k)
        pk = pdat[k - 1]
        if np.intersect1d(dates[sel], pk).size != sel.size:
            raise ValueError('month %d dates missing from monthly file' % k)
        row[sel] = np.searchsorted(pk, dates[sel])
        if not np.array_equal(pk[row[sel]], dates[sel]):
            raise ValueError('month %d row lookup failed' % k)
    cal = dict(dates=dates, month=months, day=days, row=row, pdir=pdir)
    _CAL[key] = cal
    return cal


def window_md(t):
    """Set of (month, day) in the 15-day window around evaluation date t."""
    d = eval_date(t)
    return {(x.month, x.day) for x in
            (d + dt.timedelta(days=o) for o in range(-HALF_WINDOW, HALF_WINDOW + 1))}


def candidate_rows(t, cal=None):
    """Global historical row indices eligible for evaluation day t, ascending."""
    cal = _calendar() if cal is None else cal
    md = window_md(t)
    mask = np.fromiter(((int(m), int(d)) in md
                        for m, d in zip(cal['month'], cal['day'])),
                       dtype=bool, count=cal['dates'].size)
    return np.flatnonzero(mask)


def build_table(path=None, verbose=True):
    """Build the 731 x 50 ordered historical-date table and save it."""
    path = Path(path or TABLE_PATH)
    cal = _calendar()
    n = cal['dates'].size
    rows = np.empty((NDAY, NMEM), np.int32)
    dates = np.empty((NDAY, NMEM), np.int32)
    ncand = np.empty(NDAY, np.int32)
    for t in range(NDAY):
        cand = candidate_rows(t, cal)
        ncand[t] = cand.size
        if cand.size < NMEM:
            raise ValueError('day %d has only %d candidates' % (t, cand.size))
        rng = np.random.default_rng(SEED + t + SEED_OFFSET)
        pick = rng.choice(cand.size, size=NMEM, replace=False)
        rows[t] = cand[pick]
        dates[t] = cal['dates'][rows[t]]
    meta = dict(version=VERSION, seed=SEED, seed_offset=SEED_OFFSET,
                jitter_seed=JITTER_SEED, half_window=HALF_WINDOW, nmem=NMEM,
                nday=NDAY, eval_start=EVAL_START.isoformat(),
                eval_end=eval_date(NDAY - 1).isoformat(),
                hist_start=HIST_START.isoformat(), hist_end=HIST_END.isoformat(),
                pool_dir=str(cal['pdir']), numpy=np.__version__,
                convention='month-day set of target calendar d-7..d+7; '
                           'all years merged and sorted by real date; '
                           'default_rng(1234+t+777).choice(n, 50, replace=False)')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, dates=dates, rows=rows, n_candidates=ncand,
                        meta=json.dumps(meta))
    if verbose:
        print('wrote', path, 'rows', rows.shape, 'n_candidates min/max',
              ncand.min(), ncand.max())
    _TABLE.clear()
    return load_table(path)


def load_table(path=None):
    path = str(path or TABLE_PATH)
    if path not in _TABLE:
        z = np.load(path)
        meta = json.loads(str(z['meta']))
        if meta['version'] != VERSION:
            raise ValueError('template table version %s != %s' % (meta['version'], VERSION))
        _TABLE[path] = dict(dates=np.asarray(z['dates'], np.int32),
                            rows=np.asarray(z['rows'], np.int32),
                            n_candidates=np.asarray(z['n_candidates'], np.int32),
                            meta=meta)
    return _TABLE[path]


def sample_dates(t, path=None):
    return load_table(path)['dates'][int(t)]


def sample_rows(t, path=None):
    return load_table(path)['rows'][int(t)]


def templates(t, path=None, pdir=None):
    """Return (rainfall, vpd) float32 arrays of shape (50, N) in draw order."""
    tab = load_table(path)
    pdir = Path(pdir) if pdir is not None else pool_dir()
    cal = _calendar(pdir)
    grow = tab['rows'][int(t)]
    dates = cal['dates'][grow]
    months = cal['month'][grow]
    rows_in = cal['row'][grow]
    n = None
    T = V = None
    for k in np.unique(months):
        sel = np.flatnonzero(months == k)
        P = np.load(pdir / ('pool_%02d.npy' % int(k)), mmap_mode='r')
        Vk = np.load(pdir / ('vpdp_%02d.npy' % int(k)), mmap_mode='r')
        if P.shape != Vk.shape or P.shape[0] != int((cal['month'] == k).sum()):
            raise ValueError('template/VPD shape mismatch in month %d' % int(k))
        if T is None:
            n = P.shape[1]
            T = np.empty((NMEM, n), np.float32)
            V = np.empty((NMEM, n), np.float32)
        T[sel] = P[rows_in[sel]]
        V[sel] = Vk[rows_in[sel]]
    return T, V


def jitter(t, n):
    """Random-ordering jitter, shape (50, n), unchanged stream 12345 + t."""
    return np.random.default_rng(JITTER_SEED + int(t)).random((NMEM, int(n)))


def _main():
    tab = build_table()
    meta = tab['meta']
    print(json.dumps(meta, indent=1, ensure_ascii=False))
    print('n_candidates unique:', np.unique(tab['n_candidates'], return_counts=True))
    for t in (0, 365, 453, 600, 730):
        print(t, eval_date(t), tab['n_candidates'][t], sample_dates(t)[:5],
              int(sample_dates(t).min()), int(sample_dates(t).max()))


if __name__ == '__main__':
    _main()
