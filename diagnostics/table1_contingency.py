"""
Two-by-two table of over-zeroed positions against isolated positions.

For every member and grid cell of the test period, a position is over-zeroed
when the template holds zero there and the output is wet, and isolated when
it is wet while its eight neighbors are dry. The script counts the four
cells of the table, the share of the isolated positions that are over-zeroed,
and the ratio of the two isolation rates.
"""
import os
import sys
import json
import time

import numpy as np
from scipy.ndimage import convolve
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA
import spatial_indices as SA

H, W = IA.H, IA.W
LID = IA.LID
N = IA.N
THR = 0.2
ARMS = ['rnd', 'trc', 'vpd']

NDAY = int(os.environ.get('NDAY', 731))
STEP = int(os.environ.get('STEP', 1))
NPROC = int(os.environ.get('NPROC', 1))
OUTJSON = 'over_zeroed_contingency.json'

def nbsum(Tt, size=3):
    K = np.ones((size, size), np.float64)
    out = np.empty(Tt.shape, np.float64)
    for k in range(Tt.shape[0]):
        G = IA.to_grid(Tt[k]).astype(np.float64)
        G[~np.isfinite(G)] = 0.0
        out[k] = convolve(G, K, mode='constant', cval=0.0).reshape(-1)[LID]
    return out

_ones = np.ones((1, 3, 3), np.int16)
_LND8 = None

def _land8():
    global _LND8
    if _LND8 is None:
        LND = np.zeros((1, H * W), bool)
        LND[0, LID] = True
        LND = LND.reshape(1, H, W)
        l8 = convolve(LND.astype(np.int16), _ones, mode='constant', cval=0) - LND
        _LND8 = l8.reshape(-1)[LID]
    return _LND8

def iso_batch(A, thr=THR):
    nb, _ = A.shape
    WET = np.zeros((nb, H * W), bool)
    WET[:, LID] = (A > thr)
    WET = WET.reshape(nb, H, W)
    w8 = convolve(WET.astype(np.int16), _ones, mode='constant', cval=0) - WET
    iso = WET & (w8 == 0)
    return iso.reshape(nb, -1)[:, LID]

def day_job(t):
    t0 = time.time()
    D = IA.gen2(t)
    yraw = np.asarray(D['y'], np.float32)
    ys = np.sort(yraw, axis=0)
    Tt = np.asarray(D['Tt'], np.float32)
    Vp = np.asarray(D['Vp'], np.float32)
    del D, yraw
    rnd = np.random.default_rng(12345 + t).random(Tt.shape)

    orders = {
        'rnd': SA.order_key(Tt, rnd, rnd),
        'trc': SA.order_key(Tt, nbsum(Tt, 3), rnd),
        'vpd': SA.order_key(Tt, -Vp, rnd),
    }
    is0 = (Tt == 0.0)
    rec = {}
    for arm in ARMS:
        A = np.empty_like(ys)
        np.put_along_axis(A, orders[arm], ys, axis=0)
        m0 = A > 0.0
        wetw = A > THR
        iso = iso_batch(A, THR)
        iso0 = iso_batch(A, 0.0)
        rec[arm] = dict(
            nwet=int(wetw.sum()),
            nov=int((is0 & wetw).sum()),
            nwet0=int(m0.sum()),
            nov0=int((is0 & m0).sum()),
            niso=int(iso.sum()),
            niso_ov=int((iso & is0).sum()),
            niso_ov0=int((iso & is0 & m0).sum()),
            niso0=int(iso0.sum()),
            niso0_ov=int((iso0 & is0).sum()),
        )
        del A, m0, wetw, iso, iso0
    del Tt, Vp, rnd, orders, is0
    rec['_'] = dict(t=t, sec=time.time() - t0)
    return t, rec

def rates(r):
    niso, nw, no, nio = r['niso'], r['nwet'], r['nov'], r['niso_ov']
    p = nio / niso if niso else np.nan
    base = no / nw if nw else np.nan
    a, b = nio, no - nio
    c, d = niso - nio, (nw - no) - (niso - nio)
    pa = a / no if no else np.nan
    pc = c / (nw - no) if (nw - no) else np.nan
    rr = pa / pc if (pc and np.isfinite(pa) and pc > 0) else np.nan
    e = p / base if (base and np.isfinite(p)) else np.nan
    return dict(p=p, base=base, RR=rr, enrich=e, pa=pa, pc=pc)

def table2x2(per_day, arm, tag='0'):
    if tag == '0':
        nwet = sum(r[arm]['nwet0'] for r in per_day)
        nov = sum(r[arm]['nov0'] for r in per_day)
        niso = sum(r[arm]['niso0'] for r in per_day)
        nio = sum(r[arm]['niso0_ov'] for r in per_day)
    else:
        nwet = sum(r[arm]['nwet'] for r in per_day)
        nov = sum(r[arm]['nov'] for r in per_day)
        niso = sum(r[arm]['niso'] for r in per_day)
        nio = sum(r[arm]['niso_ov'] for r in per_day)
    nwet_o = nwet - nov
    niso_o = niso - nio
    cf = nov * (niso_o / nwet_o) + niso_o if nwet_o else np.nan
    return dict(nwet=nwet, nov=nov, niso=niso, nio=nio,
                nwet_other=nwet_o, niso_other=niso_o,
                p_ov=nio / nov if nov else np.nan,
                p_oth=niso_o / nwet_o if nwet_o else np.nan,
                share_ov=nov / nwet if nwet else np.nan,
                share_iso=nio / niso if niso else np.nan,
                enrich=(nio / niso) / (nov / nwet) if nwet and niso else np.nan,
                rr=(nio / nov) / (niso_o / nwet_o) if nov and nwet_o else np.nan,
                cf_iso=cf,
                paf=1.0 - cf / niso if niso else np.nan)

def show_table(per_day, tag, title):
    print('\n' + '=' * 92)
    print(title)
    print('=' * 92)
    print('%-11s %14s %14s %9s %9s %9s' %
          ('arm', 'sample', 'isolated', 'P(iso|.)', 'share', 'share'))
    print('%-11s %14s %14s %9s %9s %9s' %
          ('', 'count', 'count', 'in group', 'of wet', 'of iso'))
    print('-' * 92)
    for arm in ARMS:
        T = table2x2(per_day, arm, tag)
        print('%-11s %14s %14s %8.2f%% %8.2f%% %8.2f%%' %
              (arm, format(T['nov'], ','), format(T['nio'], ','),
               100 * T['p_ov'], 100 * T['share_ov'], 100 * T['share_iso']))
        print('%-11s %14s %14s %8.2f%% %8.2f%% %8.2f%%' %
              ('  (other)', format(T['nwet_other'], ','), format(T['niso_other'], ','),
               100 * T['p_oth'], 100 * (1 - T['share_ov']), 100 * (1 - T['share_iso'])))
        print('%-11s %14s %14s %8.2f%% %8s %8s' %
              ('  (total)', format(T['nwet'], ','), format(T['niso'], ','),
               100 * T['niso'] / T['nwet'], '100%', '100%'))
        print('%-11s %14s %14s   RR=%.2fx  enrich=%.2fx  PAF=%.1f%%  cf=%s'
              % ('', '', '', T['rr'], T['enrich'], 100 * T['paf'],
                 format(int(round(T['cf_iso'])), ',')))
        print('-' * 92)

def main():
    days = [i for i in range(0, 731, STEP)][:NDAY]
    print('days %d: %s' % (len(days), days), flush=True)
    print('orderings %s, threshold %.1f mm, over-zeroed = template 0 and output > 0' % (ARMS, THR), flush=True)

    t0 = time.time()
    if NPROC > 1:
        with Pool(NPROC) as pool:
            res = pool.map(day_job, days)
    else:
        res = [day_job(t) for t in days]
    print('counting done in %.1f s' % (time.time() - t0), flush=True)

    out = dict(meta=dict(days=days, thr=THR, arms=ARMS,
                         ov_def='T==0 & A>0 (no truncation)'), per_day=[], summary={})
    for t, rec in res:
        row = dict(t=t)
        for arm in ARMS:
            row[arm] = rec[arm]
            row[arm].update(rates(rec[arm]))
        out['per_day'].append(row)

    print('\n' + '=' * 96)
    print('%-5s %9s %9s %9s %9s %9s %9s' %
          ('arm', 'iso per day', 'pct over-zeroed', 'baseline pct', 'RR median', 'share RR>1', 'enrichment'))
    print('-' * 96)
    for arm in ARMS:
        d = [row[arm] for row in out['per_day']]
        p = np.array([x['p'] for x in d], float)
        bs = np.array([x['base'] for x in d], float)
        rr = np.array([x['RR'] for x in d], float)
        en = np.array([x['enrich'] for x in d], float)
        iso = np.array([x['niso'] for x in d], float)
        s = dict(niso_mean=float(np.nanmean(iso)), niso_sum=float(np.nansum(iso)),
                 p_mean=float(np.nanmean(p)), p_med=float(np.nanmedian(p)),
                 base_mean=float(np.nanmean(bs)), base_med=float(np.nanmedian(bs)),
                 RR_med=float(np.nanmedian(rr)), RR_mean=float(np.nanmean(rr)),
                 RR_gt1=float(np.nanmean(rr > 1)),
                 enrich_med=float(np.nanmedian(en)))
        out['summary'][arm] = s
        print('%-5s %9.0f %9.1f %9.1f %9.2f %9.1f %9.2f' %
              (arm, s['niso_mean'], 100 * s['p_med'], 100 * s['base_med'],
               s['RR_med'], 100 * s['RR_gt1'], s['enrich_med']))

    show_table(out['per_day'], '0', '2x2 over the whole period (threshold > 0)')
    show_table(out['per_day'], '02', '2x2 over the whole period (threshold >= 0.2)')
    out['table2x2'] = {tag: {arm: table2x2(out['per_day'], arm, tag) for arm in ARMS}
                       for tag in ('0', '02')}

    print('\n  per day (p = share over-zeroed among isolated, RR = ratio of the two rates)')
    print('  %4s %-5s %8s %8s %8s %9s %8s %8s' %
          ('t', 'arm', 'niso', 'nov', 'nwet', 'p%', 'base%', 'RR'))
    for row in out['per_day']:
        for arm in ARMS:
            r = row[arm]
            print('  %4d %-5s %8d %8d %8d %8.1f %8.1f %8.2f' %
                  (row['t'], arm, r['niso'], r['nov'], r['nwet'],
                   100 * r['p'] if np.isfinite(r['p']) else -1,
                   100 * r['base'] if np.isfinite(r['base']) else -1,
                   r['RR'] if np.isfinite(r['RR']) else -1))

    print('\n  trace layer (output > 0 but < 0.2 mm) among the over-zeroed positions:')
    for arm in ARMS:
        d = [row[arm] for row in out['per_day']]
        ov, ov0 = np.array([x['nov'] for x in d], float), np.array([x['nov0'] for x in d], float)
        print('    %-4s over-zeroed (>=0.2) %9.0f  (>0) %9.0f, measurable only %.1f%%'
              % (arm, ov.sum(), ov0.sum(), 100 * ov.sum() / max(ov0.sum(), 1)))

    with open(os.path.join(config.WORK_DIR, OUTJSON), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('\nwritten %s' % OUTJSON, flush=True)

if __name__ == '__main__':
    main()
