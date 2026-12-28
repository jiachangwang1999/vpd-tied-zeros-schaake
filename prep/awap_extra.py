# -*- coding: utf-8 -*-
"""Convert the packed AWAP daily grids into arrays on the land grid.

Each Bureau file is a Unix-compressed text grid of 691 rows by 886 columns:
six header lines, then the values separated by spaces, running from north to
south. The land mask comes from the rainfall analyses and runs from south to
north, so the grid is flipped vertically before the mask is applied. That flip
is the step that fails quietly, which is why --verify compares a converted
rainfall day against the analysis file point by point.

Units. Temperature in degrees Celsius; vapor pressure in hPa, so the deficit
is formed after dividing it by ten.

Output, under config.EXTRA_DIR:

    {var}_{start}_{end}.npy   (nt, 278827) float32, memmap friendly
    dates_{start}_{end}.npy   (nt,) int32, YYYYMMDD
    meta_{start}_{end}.json   source, shape, and the days that were missing

A day whose files are incomplete is written as NaN rather than dropped, so the
time axis stays aligned with the rainfall analyses.

Usage:

    python prep/awap_extra.py --verify
    python prep/awap_extra.py
    python prep/awap_extra.py --start 19910101 --end 19911231 --workers 4
"""
import os
import sys
import json
import time
import shutil
import argparse
import subprocess
from datetime import date, timedelta
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import netCDF4 as nc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

RAW = str(config.AWAP_RAW_DIR)
RAIN_RAW = str(config.AWAP_RAIN_RAW)
RAIN_NC = str(config.OBS_FILE)
OUT = str(config.EXTRA_DIR)

# Both vapor pressure observations are required for the daily estimate.
VARS = ['tmax', 'tmin', 'vprp9am', 'vprp3pm']
DEFAULT_VARS = 'tmax,tmin,vprp9am,vprp3pm'
NROWS, NCOLS = 691, 886
MIN_BYTES = 50000

_MASK = None          # per-process: the flattened land mask, NROWS*NCOLS long


def gzip_exe():
    exe = os.environ.get('GZIP') or shutil.which('gzip')
    if not exe:
        raise SystemExit('gzip is not on PATH; set GZIP to its full path')
    return exe


def read_grid(fn):
    """Unpack one grid and parse it into a (691, 886) float32 array, north first."""
    try:
        p = subprocess.run([gzip_exe(), '-dc', fn],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError as e:
        raise RuntimeError('cannot run gzip: %s' % e)
    if p.returncode != 0 or len(p.stdout) < 1000:
        raise RuntimeError('cannot decompress (%d): %s' % (p.returncode, fn))
    lines = p.stdout.decode('ascii', 'replace').splitlines()
    if len(lines) < 7:
        raise RuntimeError('file too short: %s' % fn)
    hdr = {}
    for i in range(6):
        parts = lines[i].replace('=', ' ').split()
        if len(parts) >= 2:
            hdr[parts[0].lower()] = parts[1]
    nr, ncl = int(hdr['nrows']), int(hdr['ncols'])
    if (nr, ncl) != (NROWS, NCOLS):
        raise RuntimeError('grid is %dx%d, expected %dx%d: %s'
                           % (nr, ncl, NROWS, NCOLS, fn))
    # The whole line cannot be dropped when it holds a letter. Vapor pressure
    # is occasionally written in scientific notation, as in 8.5000992E-02, and
    # the capital E would make a line look like a header. Nine days of the
    # record are affected, all of them vprp9am; temperature never uses that
    # form, which is why the fault stayed hidden. Tokens are converted one by
    # one instead, and a row too short to be data is skipped as a trailer.
    vals = []
    for ln in lines[6:]:
        toks = ln.split()
        if len(toks) < 100:
            continue          # trailer lines: BUREAU OF METEOROLOGY, [HEADER]
        for t in toks:
            try:
                vals.append(float(t))
            except ValueError:
                raise RuntimeError('non-numeric token %r in a data row: %s'
                                   % (t, fn))
    a = np.array(vals, dtype=np.float32)
    if a.size != nr * ncl:
        raise RuntimeError('found %d values, expected %dx%d: %s'
                           % (a.size, nr, ncl, fn))
    return a.reshape(nr, ncl)


def to_land(a):
    """Flip north-south, apply the mask, and mark the sentinel values as NaN."""
    v = a[::-1, :].reshape(-1)[_MASK]
    v = v.copy()
    v[v <= -90.0] = np.nan
    return v


def to_land_rain(a, mask):
    v = a[::-1, :].reshape(-1)[mask].astype(np.float32)
    v = v.copy()
    v[v <= -90.0] = np.nan
    return v


def _init(mask_flat, varlist):
    global _MASK, VARS
    _MASK = mask_flat
    VARS = list(varlist)


def load_day(ds8):
    """Return (ds8, (nvar, nland) float32) or (ds8, None) if a file is short."""
    out = []
    for v in VARS:
        fn = os.path.join(RAW, v, '%s%s.grid.Z' % (ds8, ds8))
        if not os.path.exists(fn) or os.path.getsize(fn) < MIN_BYTES:
            return ds8, None
        try:
            out.append(to_land(read_grid(fn)))
        except Exception:
            return ds8, None
    return ds8, np.stack(out)


def daterange(a, b):
    d = a
    while d <= b:
        yield d
        d += timedelta(days=1)


def parsedate(s):
    s = s.replace('-', '')
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def get_mask():
    with nc.Dataset(RAIN_NC) as ds:
        m = np.asarray(ds['land_mask'][:])
    mask = m.astype(bool) if m.dtype != bool else m
    return mask.reshape(-1)


def verify(mask):
    """Compare a converted rainfall day with the analysis file, point by point."""
    print('[*] alignment check: packed rainfall grid against the analysis file')
    with nc.Dataset(RAIN_NC) as ds:
        t = np.asarray(ds['time'][:])
        rain = ds['rainfall']
        d0 = date(2014, 1, 1)
        tnum = int(date(2014, 1, 1).strftime('%Y%m%d'))
        try:
            from netCDF4 import num2date
            cal = ds['time'].calendar if hasattr(ds['time'], 'calendar') else 'standard'
            units = ds['time'].units
            dates = num2date(t, units=units, calendar=cal)
            want = [i for i, dd in enumerate(dates)
                    if dd.year == d0.year and dd.month == d0.month and dd.day == d0.day]
        except Exception as e:
            print('   cannot decode the time axis:', e)
            want = [0]
        if not want:
            print('   [!] 2014-01-01 is not in the file, skipping')
            return
        idx = want[0]
        ref = np.asarray(rain[idx, :])
        fn = os.path.join(RAIN_RAW, '%s%s.grid.Z' % (tnum, tnum))
        if not os.path.exists(fn):
            print('   [!] packed rainfall file not found:', fn)
            return
        got = to_land_rain(read_grid(fn), mask)
        both = np.isfinite(ref) & np.isfinite(got)
        diff = np.abs(ref[both] - got[both])
        print('   time step %d, valid points %d/%d' % (idx, both.sum(), ref.size))
        print('   identical at %.3f%% of them, largest difference %.6g'
              % ((diff == 0).mean() * 100, diff.max()))
        neg = np.asarray(read_grid(fn))[::-1, :].reshape(-1)[mask]
        pos = np.asarray(read_grid(fn)).reshape(-1)[mask]
        print('   correlation with the file after the flip %.6f, without it %.6f'
              % (np.corrcoef(ref[both], neg[both])[0, 1],
                 np.corrcoef(ref[both], pos[both])[0, 1]))
        if diff.max() == 0:
            print('   [OK] identical everywhere, so the flip and the mask agree')
        else:
            print('   [!!] the two differ, check the flip (a few points may be filled in the analysis)')


def main():
    global VARS
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='19910101')
    ap.add_argument('--end', default='20231231')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--vars', default=DEFAULT_VARS,
                    help='variables to convert, comma separated; the deficit '
                         'needs tmax,tmin,vprp9am,vprp3pm only')
    args = ap.parse_args()

    VARS = [v.strip() for v in args.vars.split(',') if v.strip()]
    assert VARS, '--vars must name at least one variable'
    assert all(v in ('tmax', 'tmin', 'vprp9am', 'vprp3pm') for v in VARS), VARS

    mask = get_mask()
    nland = int(mask.sum())
    print('[*] land points: %d' % nland)

    if args.verify:
        verify(mask)
        return

    a, b = parsedate(args.start), parsedate(args.end)
    days = list(daterange(a, b))
    nt = len(days)
    print('[*] converting %s to %s, %d days, %d variables' % (a, b, nt, len(VARS)))
    print('[*] output -> %s' % OUT)

    os.makedirs(OUT, exist_ok=True)
    # The first rainfall day needs the preceding day's maximum and vapour
    # pressures. Never wrap to the last row of the template period.
    if a == date(1991, 1, 1):
        prev = (a - timedelta(days=1)).strftime('%Y%m%d')
        boundary = {}
        for v in VARS:
            if v != 'tmin':
                fn = os.path.join(RAW, v, prev + prev + '.grid.Z')
                boundary[v] = to_land_rain(read_grid(fn), mask)
        np.savez(os.path.join(OUT, prev + '.npz'), **boundary)
    mm = {}
    for v in VARS:
        p = os.path.join(OUT, '%s_%s_%s.npy' % (v, a.strftime('%Y%m%d'), b.strftime('%Y%m%d')))
        mm[v] = np.lib.format.open_memmap(p, mode='w+', dtype=np.float32, shape=(nt, nland))
    dates = np.array([int(d.strftime('%Y%m%d')) for d in days], dtype=np.int32)
    np.save(os.path.join(OUT, 'dates_%s_%s.npy'
                         % (a.strftime('%Y%m%d'), b.strftime('%Y%m%d'))), dates)

    for v in VARS:
        mm[v][:] = np.nan

    dss = [d.strftime('%Y%m%d') for d in days]
    missing = []
    done = 0
    t0 = time.time()
    CHUNK = 64
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(mask, VARS)) as ex:
        for s in range(0, nt, CHUNK):
            block = dss[s:s + CHUNK]
            # ex.map keeps the order, so the j-th result belongs to block[j].
            # Looking a date up with block.index would go wrong on a duplicate.
            for j, (ds8, arr) in enumerate(ex.map(load_day, block)):
                assert ds8 == block[j], (ds8, block[j])
                i = s + j
                if arr is None:
                    missing.append(ds8)
                else:
                    for k, v in enumerate(VARS):
                        mm[v][i, :] = arr[k]
                done += 1
            el = time.time() - t0
            rate = done / el if el > 0 else 0
            eta = (nt - done) / max(rate, 1e-9)
            print('[%d/%d] %d%%  %.1f days/s  %.1f min left  %d missing'
                  % (done, nt, done * 100 // nt, rate, eta / 60, len(missing)),
                  flush=True)

    for v in VARS:
        mm[v].flush()
    del mm

    meta = {
        'source': RAW,
        'variables': VARS,
        'units': {'tmax': 'degC', 'tmin': 'degC', 'vprp9am': 'hPa', 'vprp3pm': 'hPa'},
        'grid': [NROWS, NCOLS],
        'flip_vertical': True,
        'nland': nland,
        'start': str(a), 'end': str(b), 'nt': nt,
        'missing_days': missing,
    }
    with open(os.path.join(OUT, 'meta_%s_%s.json'
                           % (a.strftime('%Y%m%d'), b.strftime('%Y%m%d'))),
              'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print('-' * 60)
    print('done in %.1f minutes, %d days missing' % ((time.time() - t0) / 60, len(missing)))
    if missing:
        print('  first ten:', missing[:10])
        print('  (rerunning the download fills them in, then run this again)')


if __name__ == '__main__':
    main()
