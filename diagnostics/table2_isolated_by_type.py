# -*- coding: utf-8 -*-
"""
Isolated wet positions by sample type under each ordering.

Counts the isolated positions of each ordering among three arms (random,
surrounding rainfall, VPD), splits them into the over-zeroed positions and
the other wet positions, and follows the comparisons random -> surrounding
rainfall and random -> VPD into the positions that disappear and those that
appear. The isolated positions are also stratified by the observed rainfall
of the cell.

Usage: NDAY=731 STEP=1 NPROC=8 python table2_isolated_by_type.py
"""
import os
import sys
import json
import time

import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA
import spatial_indices as SA
from table1_contingency import iso_batch, nbsum

THR = 0.0
ARMS = ['rnd', 'trc', 'vpd']
NAME = {'rnd': 'Random', 'trc': 'Surrounding rainfall', 'vpd': 'VPD'}
PAIRS = [('rnd', 'trc'), ('rnd', 'vpd')]
EDGES = [0.2, 1.0, 5.0]
BINL = ['0', '(0,0.2]', '(0.2,1]', '(1,5]', '>5']

NDAY = int(os.environ.get('NDAY', 731))
STEP = int(os.environ.get('STEP', 1))
NPROC = int(os.environ.get('NPROC', 1))
OUTJSON = 'isolated_by_type.json'

def obs_bin(o):
    k = np.where(o > 0.0, 1 + np.digitize(o, EDGES), 0).astype(np.int8)
    return k

def day_job(t):
    t0 = time.time()
    D = IA.gen2(t)
    yraw = np.asarray(D['y'], np.float32)
    ys = np.sort(yraw, axis=0)
    Tt = np.asarray(D['Tt'], np.float32)
    Vp = np.asarray(D['Vp'], np.float32)
    o = np.asarray(D['o'], np.float64)
    del D, yraw

    rnd = np.random.default_rng(12345 + t).random(Tt.shape)
    is0 = (Tt == 0.0)
    keys = {'rnd': rnd, 'trc': nbsum(Tt, 3), 'vpd': -Vp}
    kb = obs_bin(o)

    iso, wet, rec = {}, {}, dict(t=t)
    for a in ARMS:
        A = np.empty_like(ys)
        np.put_along_axis(A, SA.order_key(Tt, keys[a], rnd), ys, axis=0)
        iso[a] = iso_batch(A, THR)
        wet[a] = (A > THR)
        del A
        rec['niso_' + a] = int(iso[a].sum())
        rec['niso_ov_' + a] = int((iso[a] & is0).sum())
        rec['bin_' + a] = [int((iso[a] & (kb == k)[None, :]).sum()) for k in range(5)]
    del Tt, Vp, rnd, keys, ys

    for x, y in PAIRS:
        both = iso[x] & iso[y]
        gone = iso[x] & ~iso[y]
        born = iso[y] & ~iso[x]
        rec['%s_%s' % (x, y)] = dict(
            both=int(both.sum()), gone=int(gone.sum()), born=int(born.sum()),
            both_ov=int((both & is0).sum()),
            gone_ov=int((gone & is0).sum()),
            born_ov=int((born & is0).sum()),
            gone_selfdry=int((gone & ~wet[y]).sum()),
            born_selfdry=int((born & ~wet[x]).sum()),
            gone_bin=[int((gone & (kb == k)[None, :]).sum()) for k in range(5)],
            born_bin=[int((born & (kb == k)[None, :]).sum()) for k in range(5)],
        )
        del both, gone, born

    rec['sec'] = time.time() - t0
    del iso, wet, is0, kb
    return t, rec

def main():
    days = [i for i in range(0, 731, STEP)][:NDAY]
    print('days %d: %s' % (len(days), days), flush=True)
    print('orderings %s, threshold > 0, eight dry neighbors' % ARMS, flush=True)

    t0 = time.time()
    if NPROC > 1:
        with Pool(NPROC) as pool:
            res = pool.map(day_job, days)
    else:
        res = [day_job(t) for t in days]
    print('counting done in %.1f s' % (time.time() - t0), flush=True)

    rows = [r for _, r in sorted(res, key=lambda x: x[0])]
    nd = len(rows)

    bad = []
    for r in rows:
        for a in ARMS:
            if sum(r['bin_' + a]) != r['niso_' + a]:
                bad.append((r['t'], a, 'bin'))
            if r['niso_ov_' + a] > r['niso_' + a]:
                bad.append((r['t'], a, 'ov>iso'))
        for x, y in PAIRS:
            d = r['%s_%s' % (x, y)]
            if d['both'] + d['gone'] != r['niso_' + x]: bad.append((r['t'], x + y, 'x'))
            if d['both'] + d['born'] != r['niso_' + y]: bad.append((r['t'], x + y, 'y'))
            if sum(d['gone_bin']) != d['gone']: bad.append((r['t'], x + y, 'gone_bin'))
            if sum(d['born_bin']) != d['born']: bad.append((r['t'], x + y, 'born_bin'))
    print('identity check: %s' % ('all passed' if not bad else 'FAIL %s' % bad[:6]), flush=True)

    def pct(a, b):
        return 100.0 * a / b if b else float('nan')

    S = dict(niso={a: sum(r['niso_' + a] for r in rows) for a in ARMS},
             ov={a: sum(r['niso_ov_' + a] for r in rows) for a in ARMS},
             bin={a: [sum(r['bin_' + a][k] for r in rows) for k in range(5)] for a in ARMS})
    P = {x + '_' + y: {k: sum(r['%s_%s' % (x, y)][k] for r in rows)
                       for k in ('both', 'gone', 'born', 'both_ov', 'gone_ov', 'born_ov',
                                 'gone_selfdry', 'born_selfdry')}
         for x, y in PAIRS}
    for x, y in PAIRS:
        for k in ('gone_bin', 'born_bin'):
            P[x + '_' + y][k] = [sum(r['%s_%s' % (x, y)][k][i] for r in rows) for i in range(5)]

    print('\n' + '=' * 96)
    print('[A] isolated positions of the three orderings over %d days, in cell-members' % nd)
    print('=' * 96)
    print('%-20s %14s %14s %8s %14s %8s' % ('arm', 'isolated', 'over-zeroed', 'share', 'other wet', 'share'))
    for a in ARMS:
        n, v = S['niso'][a], S['ov'][a]
        print('%-20s %14s %14s %7.2f%% %14s %7.2f%%'
              % (NAME[a], format(n, ','), format(v, ','), pct(v, n), format(n - v, ','), pct(n - v, n)))
    print()
    print('%-20s %9s %9s %9s %9s' % ('', 'isolated', 'daily', 'vs RND', 'ov vs RND'))
    for a in ARMS:
        print('%-20s %9s %9.1f %+8.1f%% %+9.1f%%'
              % (NAME[a], format(S['niso'][a], ','), S['niso'][a] / nd / 50,
                 pct(S['niso'][a] - S['niso']['rnd'], S['niso']['rnd']),
                 pct(S['ov'][a] - S['ov']['rnd'], S['ov']['rnd'])))

    print('\n' + '=' * 96)
    print('[B] the two comparisons (gone = isolated in the first ordering only)')
    print('=' * 96)
    for x, y in PAIRS:
        d = P[x + '_' + y]
        print('\n--- %s -> %s ---' % (NAME[x], NAME[y]))
        print('  both %13s   gone %13s   born %13s   net %+13s'
              % (format(d['both'], ','), format(d['gone'], ','), format(d['born'], ','),
                 format(d['born'] - d['gone'], ',')))
        print('  gone: over-zeroed %13s (%.2f%%)   other wet %13s'
              % (format(d['gone_ov'], ','), pct(d['gone_ov'], d['gone']),
                 format(d['gone'] - d['gone_ov'], ',')))
        print('  born: over-zeroed %13s (%.2f%%)   other wet %13s'
              % (format(d['born_ov'], ','), pct(d['born_ov'], d['born']),
                 format(d['born'] - d['born_ov'], ',')))
        print('  gone and dry in the second ordering %12s (%.2f%%)'
              % (format(d['gone_selfdry'], ','), pct(d['gone_selfdry'], d['gone'])))
        print('  born and dry in the first ordering  %12s (%.2f%%)'
              % (format(d['born_selfdry'], ','), pct(d['born_selfdry'], d['born'])))

    print('\n' + '=' * 96)
    print('[C] isolated positions by the observed rainfall of the cell (share of the total)')
    print('=' * 96)
    print('%-10s %14s %14s %14s' % ('obs bin', NAME['rnd'], NAME['trc'], NAME['vpd']))
    for k in range(5):
        print('%-10s %13.2f%% %13.2f%% %13.2f%%'
              % (BINL[k], pct(S['bin']['rnd'][k], S['niso']['rnd']),
                 pct(S['bin']['trc'][k], S['niso']['trc']),
                 pct(S['bin']['vpd'][k], S['niso']['vpd'])))
    print('\n  absolute counts (cell-members):')
    for a in ARMS:
        print('  %-20s %s' % (NAME[a], ' / '.join(format(v, ',') for v in S['bin'][a])))
    print('\n  isolated positions whose own observation is wet (>0.2 / >1 / >5 mm):')
    for a in ARMS:
        b = S['bin'][a]
        print('  %-20s >0.2 cumulative %6.2f%%   >1 %6.2f%%   >5 %6.2f%%'
              % (NAME[a], pct(b[2] + b[3] + b[4], S['niso'][a]),
                 pct(b[3] + b[4], S['niso'][a]), pct(b[4], S['niso'][a])))

    out = dict(meta=dict(days=days, thr=THR, arms=ARMS, pairs=PAIRS,
                         iso='>0 wet, 8-neighborhood dry, no land-neighbor constraint',
                         obs_bins=BINL, n_day=nd, n_mem=50,
                         note='bin_* by the observed rainfall of the cell'),
               sum=dict(niso=S['niso'], ov=S['ov'], bin=S['bin'], pairs=P),
               per_day=rows)
    json.dump(out, open(os.path.join(config.WORK_DIR, OUTJSON), 'w', encoding='utf-8'), ensure_ascii=False)
    print('\nwritten %s  (%.1f s)' % (OUTJSON, time.time() - t0))

if __name__ == '__main__':
    main()
