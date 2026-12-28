# -*- coding: utf-8 -*-
"""
Template pool for the Schaake shuffle.

For every calendar month, stack all observed daily rainfall fields of the
template period (1 January 1991 - 31 December 2023, 12,053 days) into one
matrix, and store the vapor pressure deficit of the same days in a matrix
of the same shape and row order, so that row i of the two matrices is one
day. Output, for month k:

    pool_KK.npy    observed rainfall (mm/day, float32)
    vpdp_KK.npy    vapor pressure deficit (kPa, float32)
    pdat_KK.npy    date of each row (int32, YYYYMMDD)

Usage: python build_template_pool.py
"""
import os, sys, json, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from vpd_methods import deficit

import numpy as np
import datetime as dt

POOL_DIR = str(config.POOL_DIR)
OBS_NC = str(config.OBS_FILE)
EXTRA = str(config.EXTRA_DIR)

START = dt.date(1991, 1, 1)
END = dt.date(2023, 12, 31)
NT = (END - START).days + 1          # 12,053
TAG = '19910101_20231231'
DATE_F = os.path.join(EXTRA, f'dates_{TAG}.npy')
BASE = (START - dt.date(1991, 1, 1)).days

def log(m):
    print(m, flush=True)

def es_kpa(T):
    return 0.6108 * np.exp(17.27 * T / (T + 237.3))

def main():
    t0 = time.time()
    os.makedirs(POOL_DIR, exist_ok=True)
    import netCDF4 as nc4
    from netCDF4 import num2date

    dat = np.load(DATE_F).astype(np.int32)
    assert dat.size == NT, f'date vector has {dat.size} entries, expected {NT}'
    assert dat[0] == 19910101 and dat[-1] == 20231231, 'date vector has the wrong ends'
    assert np.all(np.diff(dat) > 0), 'date vector is not strictly increasing'
    log('date vector: %d days, %d to %d' % (dat.size, dat[0], dat[-1]))

    d = nc4.Dataset(OBS_NC)
    tvar = d.variables['time']
    cal = getattr(tvar, 'calendar', 'standard')
    tt = np.asarray(tvar[:])
    dts = num2date(tt, units=tvar.units, calendar=cal)
    nc_dates = np.array([x.year * 10000 + x.month * 100 + x.day for x in dts], np.int64)
    log('netCDF time axis: %d rows, %d to %d' % (nc_dates.size, nc_dates[0], nc_dates[-1]))
    if nc_dates.size < BASE + NT:
        raise SystemExit('the netCDF time axis is too short')
    seg = nc_dates[BASE:BASE + NT]
    if not np.array_equal(seg, dat):
        bad = np.nonzero(seg != dat)[0][:10]
        raise SystemExit('netCDF dates disagree with the dates file, first rows %s' % bad)
    log('netCDF rows %d..%d match the dates file' % (BASE, BASE + NT - 1))

    lm = np.asarray(d.variables['land_mask'][:])
    glat = np.asarray(d.variables['lat'][:], np.float64)
    glon = np.asarray(d.variables['lon'][:], np.float64)
    la = np.asarray(d.variables['lat_land'][:], np.float64)
    lo = np.asarray(d.variables['lon_land'][:], np.float64)
    ij = np.argwhere(lm == 1)
    ok_lat = bool(np.allclose(glat[ij[:, 0]], la))
    ok_lon = bool(np.allclose(glon[ij[:, 1]], lo))
    log('land-point order check: lat %s / lon %s (n=%d)' % (ok_lat, ok_lon, la.size))
    if not (ok_lat and ok_lon):
        raise SystemExit('land-point order differs, stopping')
    if la.size != 278827:
        raise SystemExit('number of land points %d != 278827' % la.size)

    tm = np.load(os.path.join(EXTRA, f'tmax_{TAG}.npy'), mmap_mode='r')
    tn = np.load(os.path.join(EXTRA, f'tmin_{TAG}.npy'), mmap_mode='r')
    v9 = np.load(os.path.join(EXTRA, f'vprp9am_{TAG}.npy'), mmap_mode='r')
    method = os.environ.get('VPD_METHOD', 'awra')
    folder = os.environ.get('VPD_15_DIR') or EXTRA
    boundary = np.load(os.path.join(folder, '19901231.npz'))
    inputs = [('tmax', tm), ('tmin', tn), ('vprp9am', v9)]
    if method != 'aligned09':
        v15 = np.load(os.path.join(folder, f'vprp3pm_{TAG}.npy'), mmap_mode='r')
        inputs.append(('vprp3pm', v15))
    for nm_, arr in inputs:
        assert arr.shape == (NT, la.size), f'{nm_} has shape {arr.shape}, expected {(NT, la.size)}'
    log('input arrays have shape (%d, %d)' % (NT, la.size))

    mon = ((dat // 100) % 100).astype(np.int64)
    stats, dropped = [], []
    for k in range(1, 13):
        sel_all = np.where(mon == k)[0]
        t1 = time.time()

        # Lag on the complete calendar before selecting monthly templates.
        def previous(arr, name):
            values = arr[np.maximum(sel_all - 1, 0)]
            if sel_all[0] == 0:
                values[0] = boundary[name]
            return values
        Tmax = previous(tm, 'tmax')
        Tmin = np.asarray(tn[sel_all], np.float32)
        Vp = previous(v9, 'vprp9am')
        P15 = None if method == 'aligned09' else previous(v15, 'vprp3pm')
        n_drop = 0
        sel = sel_all
        nck = BASE + sel

        vpd = deficit(Tmax, Tmin, Vp, P15, method)
        if not np.isfinite(vpd).all():
            raise ValueError(f'Incomplete aligned weather data for month {k}')
        del Tmax, Tmin, Vp, P15

        R = np.asarray(d.variables['rainfall'][nck, :], np.float32)
        if not np.isfinite(R).all():
            raise SystemExit('rainfall of month %d holds NaN; the observation file has gaps' % k)

        np.save(os.path.join(POOL_DIR, 'pool_%02d.npy' % k), R)
        np.save(os.path.join(POOL_DIR, 'vpdp_%02d.npy' % k), vpd)
        np.save(os.path.join(POOL_DIR, 'pdat_%02d.npy' % k), dat[sel])

        p14 = os.path.join(POOL_DIR, 'pool14', 'pool_%02d.npy' % k)
        if os.path.exists(p14):
            A = np.load(p14, mmap_mode='r')
            if A.shape[0] <= R.shape[0]:
                same = np.array_equal(np.asarray(R[-A.shape[0]:]), np.asarray(A))
                log('     the last %d rows match the earlier pool exactly: %s' % (A.shape[0], same))
                if not same:
                    raise SystemExit('cross-check of month %d against the earlier pool failed, stopping' % k)
            else:
                log('     [!] the earlier pool has %d rows, this one %d, cross-check skipped'
                    % (A.shape[0], R.shape[0]))

        vpd_neg_raw = float((vpd <= 0).mean())
        corr = float(np.corrcoef(R.ravel()[::37], vpd.ravel()[::37])[0, 1])
        stats.append(dict(month=k, nday=int(sel.size), n_drop=n_drop,
                          wet=float((R > 0.2).mean()), zero=float((R == 0).mean()),
                          vpd_med=float(np.median(vpd)), vpd_zero=vpd_neg_raw,
                          corr=corr))
        log('  month %2d: %4d days (%d dropped), wet %.3f, zero %.3f, median VPD %.2f kPa '
            'corr(rain, VPD) %+.3f  %.1fs'
            % (k, sel.size, n_drop, stats[-1]['wet'], stats[-1]['zero'],
               stats[-1]['vpd_med'], corr, time.time() - t1))
        del R, vpd

    d.close()

    tot = sum(s['nday'] for s in stats)
    wet_all = sum(s['wet'] * s['nday'] for s in stats) / tot
    zero_all = sum(s['zero'] * s['nday'] for s in stats) / tot
    log('%d days in total (%d dropped), dry frequency %.4f, wet (>0.2 mm) %.4f'
        % (tot, len(dropped), zero_all, wet_all))

    meta = dict(method=method, boundary_dir=folder, source_nc=OBS_NC, date_file=DATE_F, extra=EXTRA,
                start=str(START), end=str(END), nt=NT, nday_used=tot,
                nland=int(la.size),
                dropped_days=sorted(dropped),
                nmem_pool={str(s['month']): s['nday'] for s in stats},
                vpd_def='vpd_methods.deficit in kPa, Tmax and pressures d-1, Tmin d',
                checks=dict(nc_date_axis=True, land_order=True, require_complete=True),
                months=stats, minutes=(time.time() - t0) / 60.0)
    with open(os.path.join(POOL_DIR, 'meta.json'), 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    log('done in %.1f min -> %s' % ((time.time() - t0) / 60, POOL_DIR))

if __name__ == '__main__':
    main()
