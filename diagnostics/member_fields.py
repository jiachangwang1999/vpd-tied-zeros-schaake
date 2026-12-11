# -*- coding: utf-8 -*-
"""
Daily metrics of one member field under the four configurations.

The configurations are the calibrated ensemble without ordering, the
Schaake shuffle with random tie-breaking, the shuffle with the tied zeros
ordered by the surrounding rainfall, and the shuffle with them ordered by
the vapor pressure deficit. Each metric is computed member by member,
averaged over members and then over days.
"""
import os, sys, json, time

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA
import spatial_indices as SA
import rank_dependence as RV

M = 50
NDAY = int(os.environ.get('NDAY', 731))
STEP = int(os.environ.get('STEP', 1))
NM_USE = int(os.environ.get('NM_USE', 25))
DAYS = [5 + STEP * i for i in range(NDAY) if 5 + STEP * i < 731]
MEM = list(range(0, M, M // NM_USE))[:NM_USE]

ARMS = ['scc', 'rnd', 'trc', 'vpd']
THRS = SA.THRS          # 0.2 / 2.0 / 10.0
SCALES = SA.SCALES      # 1 3 5 9 17 33
IFSS = SCALES.index(33)

def nb_sum(Tt, size=5):
    out = np.empty_like(Tt)
    for k in range(Tt.shape[0]):
        G = IA.to_grid(Tt[k]).astype(np.float64)
        m = np.isfinite(G)
        s = uniform_filter(np.where(m, G, 0.0), size, mode='constant') * float(size * size)
        out[k] = s.reshape(-1)[IA.LID]
    return out

def iso_cnt(G):
    return int(IA.iso_mask(G).reshape(-1)[IA.LID].sum())

def one_member(F, OG, CO, VO, thr_obj, M8, tri_o):
    CF = {th: SA.prep(F >= th) for th in THRS}
    fss, sd = SA.fss_pair(CF, CO)
    vv = SA.vario(F)
    vr = [vv[i] / VO[i] if VO[i] > 0 else np.nan for i in range(len(SA.LAGS))]
    s = SA.sal(F, OG, thr_obj)
    tri_f = float(np.mean(RV.tri_field(F)[M8]))
    row = dict(iso=iso_cnt(F),
               RD=float((tri_f - tri_o) / (tri_f + tri_o)) if (tri_f + tri_o) > 0 else np.nan,
               sd=float(sd[0.2]),
               fss=[float(x) for x in fss[0.2]],
               varr=[float(x) for x in vr])
    if s is not None:
        row.update(S=s['S'], A=s['A'], L1=s['L1'], L2=s['L2'], L=s['L'],
                   nobj=float(s['nobj']), maxarea=float(s['maxarea']))
    else:
        row.update(S=np.nan, A=np.nan, L1=np.nan, L2=np.nan, L=np.nan,
                   nobj=np.nan, maxarea=np.nan)
    return row

KEYS = ['iso', 'RD', 'S', 'A', 'L', 'nobj', 'maxarea', 'sd'] + \
       ['fss_%d' % i for i in range(len(SCALES))] + ['var_%d' % i for i in range(len(SA.LAGS))]
DIR = dict(iso=-1, RD=-1, S=None, A=None, L=-1, nobj=None, maxarea=None, sd=None)
DIR.update({'fss_%d' % i: 1 for i in range(len(SCALES))})
DIR.update({'var_%d' % i: None for i in range(len(SA.LAGS))})

def flat(row):
    d = {k: row.get(k, np.nan) for k in KEYS if not k.startswith('fss') and not k.startswith('var')}
    for i in range(len(SCALES)):
        d['fss_%d' % i] = row['fss'][i]
    for i in range(len(SA.LAGS)):
        d['var_%d' % i] = row['varr'][i]
    return d

def main():
    t0 = time.time()
    M8, _ = RV.fixed_masks()
    print('day %d (%s to %s), %d members, orderings %s'
          % (len(DAYS), IA.date_of(DAYS[0]), IA.date_of(DAYS[-1]), len(MEM), '/'.join(ARMS)),
          flush=True)

    per = {a: [] for a in ARMS}
    obs = []
    for t in DAYS:
        D = IA.gen2(t)
        o = np.asarray(D['o'], np.float64)
        yraw = np.asarray(D['y'], np.float32)
        ys = np.sort(yraw, axis=0)
        Tt = D['Tt']; Vp = D['Vp']
        rnd = np.random.default_rng(12345 + t).random(Tt.shape)

        rk = dict(rnd=SA.invert(SA.order_key(Tt, rnd, rnd)),
                  trc=SA.invert(SA.order_key(Tt, nb_sum(Tt, 5), rnd)),
                  vpd=SA.invert(SA.order_key(Tt, -Vp, rnd)))

        OG = SA.griddify(o)
        CO = {th: SA.prep(OG >= th) for th in THRS}
        VO = SA.vario(OG)
        tri_o = float(np.mean(RV.tri_field(OG)[M8]))
        v07 = OG[IA.LANDM] > 0.1
        thr_obj = float(np.percentile(OG[IA.LANDM][v07], 95)) if v07.sum() >= 100 else np.nan
        so = SA.sal(OG, OG, thr_obj)
        obs.append(dict(iso=iso_cnt(OG), sd=float(SA.fss_pair(CO, CO)[1][0.2]),
                        nobj=float(so['nobj']) if so else np.nan,
                        maxarea=float(so['maxarea']) if so else np.nan))

        acc = {}
        for arm in ARMS:
            R = []
            for m in MEM:
                F = SA.griddify(yraw[m] if arm == 'scc' else ys[rk[arm][m], np.arange(IA.N)])
                R.append(flat(one_member(F, OG, CO, VO, thr_obj, M8, tri_o)))
            acc[arm] = {k: float(np.nanmean([r[k] for r in R])) for k in KEYS}
        for a in ARMS:
            per[a].append({k: acc[a][k] for k in KEYS})

        print('  t=%3d %s  iso ' % (t, IA.date_of(t)) +
              ' / '.join('%s %.0f' % (a, acc[a]['iso']) for a in ARMS) +
              '   S ' + ' / '.join('%s %+.2f' % (a, acc[a]['S']) for a in ARMS) +
              '   sd ' + ' / '.join('%s %.3f' % (a, acc[a]['sd']) for a in ARMS), flush=True)
        del D, ys, rk, OG, CO

    def arr(a, k):
        return np.array([r[k] for r in per[a]], np.float64)

    O = {k: float(np.nanmean([r[k] for r in obs])) for k in ('iso', 'nobj', 'maxarea', 'sd')}
    summ = {}
    for a in ARMS:
        summ[a] = {k: float(np.nanmean(arr(a, k))) for k in KEYS}

    OD = dict(O); OD['S'] = 0.0; OD['L'] = 0.0
    norm = {}
    for k in ('S', 'nobj', 'maxarea', 'sd', 'iso'):
        ov = OD[k]
        den = abs(summ['scc'][k] - ov)
        norm[k] = {}
        for a in ARMS:
            norm[k][a] = float(abs(summ[a][k] - ov) / den) if den > 1e-12 else np.nan
    rel = {k: {a: float(100 * (summ[a][k] - summ['scc'][k]) / abs(summ['scc'][k]))
               for a in ARMS} for k in KEYS if abs(summ['scc'][k]) > 1e-12}

    steps = [('rnd', 'scc'), ('trc', 'rnd'), ('vpd', 'trc'), ('vpd', 'rnd')]
    pair = {}
    for hi, lo in steps:
        d = {}
        for k in KEYS:
            x = arr(hi, k) - arr(lo, k)
            x = x[np.isfinite(x)]
            if x.size < 5:
                d[k] = (np.nan, np.nan)
                continue
            d[k] = (float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(x.size) + 1e-12)))
        pair['%s-%s' % (hi, lo)] = d

    out = dict(nday=len(DAYS), nmem=len(MEM), arms=ARMS, days=[IA.date_of(t) for t in DAYS],
               obs=O, summary=summ, norm=norm, rel=rel,
               pair={k: {kk: list(vv) for kk, vv in v.items()} for k, v in pair.items()},
               meta=dict(scales=SCALES, km=[s * 5.57 for s in SCALES], lags=SA.LAGS,
                         thr=THRS),
               per_day={a: per[a] for a in ARMS}, obs_day=obs)
    with open(os.path.join(config.WORK_DIR, 'member_scores.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)

    report(out, t0)

def report(out, t0=None):
    ARMS = out['arms']; summ = out['summary']; O = out['obs']
    norm = out['norm']; pair = out['pair']; rel = out.get('rel', {})
    SCALES = out['meta']['scales']; LAGS = out['meta']['lags']
    W = 9
    print('\n' + '=' * 104)
    print('main results (%d days x %d members; lower isolated count and RD are better)'
          % (out['nday'], out['nmem']))
    print('%-16s %*s %s' % ('metric', W, 'obs', ' '.join('%*s' % (W, a) for a in ARMS)))

    def line(nm, key, fmt, sc=1.0, obskey=None):
        body = fmt[1:]                       # '+.3f' / '.1f' / '.0f'
        spec = (body[0] + str(W) + body[1:]) if body[0] in '+- 0' else (str(W) + body)
        vals = ' '.join(('{:%s}' % spec).format(sc * summ[a][key]) for a in ARMS)
        o = ('{:%s}' % spec).format(sc * O[obskey]) if obskey else '%*s' % (W, '—')
        print('%-16s %s %s' % (nm, o, vals))

    line('isolated/member', 'iso', '%.1f', obskey='iso')
    line('RD', 'RD', '%.4f')
    line('SAL S', 'S', '%+.3f')
    line('SAL A', 'A', '%+.3f')
    line('SAL L', 'L', '%.3f')
    line('rain objects', 'nobj', '%.0f', obskey='nobj')
    line('largest object, pct', 'maxarea', '%.1f', sc=100.0, obskey='maxarea')
    line('sd33 @0.2mm', 'sd', '%.3f', obskey='sd')

    print('\n  FSS at 0.2 mm (windows 1/3/5/9/17/33 cells = 6/17/28/50/95/184 km)')
    for i, s_ in enumerate(SCALES):
        print('    %4d cells %s %s' % (s_, '%*s' % (W, ''),
                                    ' '.join('%*.3f' % (W, summ[a]['fss_%d' % i]) for a in ARMS)))
    print('\n  gamma(h)/gamma_obs (1.00 as observed, >1 noisier, <1 smoother)')
    for i, h in enumerate(LAGS):
        print('    %4d cells %s %s' % (h, '%*s' % (W, ''),
                                    ' '.join('%*.2f' % (W, summ[a]['var_%d' % i]) for a in ARMS)))

    print('\n---- distance to the observation (|arm-obs| / |calibration-obs|) ----')
    for k, nm in (('iso', 'isolated'), ('S', 'SAL S'), ('nobj', 'objects'),
                  ('maxarea', 'largest object'), ('sd', 'sd33')):
        print('  %-8s ' % nm + ' '.join('%s %.2f' % (a, norm[k][a]) for a in ARMS))

    print('\n---- paired differences step by step (mean / t; |t|>2 separates) ----')
    for lab, key in (('isolated', 'iso'), ('RD', 'RD'), ('SAL S', 'S'), ('objects', 'nobj'),
                     ('sd33', 'sd'), ('FSS@184km', 'fss_5')):
        print('  %-10s ' % lab + '  '.join('%s: %+.3f/t%+.1f'
                                           % (st, pair[st][key][0], pair[st][key][1])
                                           for st in ('rnd-scc', 'trc-rnd', 'vpd-trc', 'vpd-rnd')))
    if t0 is not None:
        print('\nfinished in %.1f min' % ((time.time() - t0) / 60))
    print('written %s' % os.path.join(config.WORK_DIR, 'member_fields.json'))

if __name__ == '__main__':
    if '--report' in sys.argv:
        report(json.load(open(os.path.join(config.WORK_DIR, 'member_scores.json'), encoding='utf-8')))
    else:
        main()
