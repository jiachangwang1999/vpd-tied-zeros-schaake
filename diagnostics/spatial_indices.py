# -*- coding: utf-8 -*-
"""
Spatial verification indices for single-member fields.

Fractions skill score (Roberts and Lean, 2008), the structure, amplitude and
location components of SAL (Wernli et al., 2008), and the neighborhood sums
used as a key when the tied zeros are ordered by the surrounding rainfall.

All of them are computed member by member. Scores that aggregate the
ensemble first, such as probability fields or ensemble-mean fields, are
identical under every ordering, because the marginal of a cell is untouched.
"""
import os, sys, json, time

import numpy as np
from scipy.ndimage import label, sum as ndsum, maximum as ndmax, uniform_filter, convolve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA

M = 50
H, W = IA.H, IA.W
LID = IA.LID
LM = IA.LANDM
NLAND = int(LM.sum())

NDAY = int(os.environ.get('NDAY', 731))
STEP = int(os.environ.get('STEP', 1))
NM_USE = int(os.environ.get('NM_USE', 25))
DAYS = [5 + STEP * i for i in range(NDAY) if 5 + STEP * i < 731]
MEM = list(range(0, M, M // NM_USE))[:NM_USE]
NB = 5

SCALES = [1, 3, 5, 9, 17, 33]
THRS = [0.2, 2.0, 10.0]
HMAX = max(SCALES) // 2

_lat = (np.arange(H) + IA.I0) * 0.05 - 90.0
_lon = (np.arange(W) + IA.J0) * 0.05 - 180.0
YL = (_lat - _lat.mean()) * 110.574
XL = (_lon - _lon.mean()) * 111.320 * np.cos(np.deg2rad(_lat.mean()))
XX, YY = np.meshgrid(XL, YL)
D_DIAG = float(np.hypot(YL.max() - YL.min(), XL.max() - XL.min()))
CONN8 = np.ones((3, 3), bool)

def griddify(v):
    G = np.zeros(H * W, np.float32)
    G[LID] = v
    return G.reshape(H, W)

def prep(I):
    P = np.pad(np.asarray(I, np.float64), HMAX, mode='constant')
    C = np.cumsum(np.cumsum(P, 0), 1)
    return np.pad(C, ((1, 0), (1, 0)))

def wsum(C, s):
    hh = s // 2
    a = HMAX - hh; b = HMAX + hh + 1
    return (C[b:b + H, b:b + W] - C[a:a + H, b:b + W]
            - C[b:b + H, a:a + W] + C[a:a + H, a:a + W])

def fss_pair(CF, CO):
    out = {}; sd = {}
    for th in THRS:
        row = []
        for s in SCALES:
            oa = wsum(CF[th], s) / (s * s)
            ob = wsum(CO[th], s) / (s * s)
            mse = float(np.mean((oa[LM] - ob[LM]) ** 2))
            ref = float(np.mean(oa[LM] ** 2) + np.mean(ob[LM] ** 2))
            row.append(1.0 - mse / ref if ref > 0 else np.nan)
        out[th] = row
        sd[th] = float(np.std((wsum(CF[th], 33) / 1089.0)[LM]))
    return out, sd

def sal(F, R, thr):
    bf = F >= thr; br = R >= thr
    lf, nf = label(bf, structure=CONN8)
    lr, nr = label(br, structure=CONN8)
    if nf == 0 or nr == 0:
        return None

    def parts(G, lab, n):
        f = lab.ravel(); g = G.ravel()
        cnt = np.bincount(f, minlength=n + 1)[1:].astype(np.float64)
        Rn = np.bincount(f, weights=g, minlength=n + 1)[1:]
        keep = Rn > 0
        cnt = cnt[keep]; Rn = Rn[keep]
        Rmx = ndmax(G, lab, index=np.arange(1, n + 1))[keep]
        cx = np.bincount(f, weights=g * XX.ravel(), minlength=n + 1)[1:][keep] / Rn
        cy = np.bincount(f, weights=g * YY.ravel(), minlength=n + 1)[1:][keep] / Rn
        Vn = Rn / np.maximum(Rmx, 1e-12)
        return dict(Rn=Rn, cx=cx, cy=cy, area=cnt,
                    V=float(np.sum(Rn * Vn) / np.sum(Rn)))

    pf = parts(F, lf, nf); pr = parts(R, lr, nr)
    Vf, Vo = pf['V'], pr['V']
    S = (Vf - Vo) / (0.5 * (Vf + Vo))
    Df = float(F[LM].mean()); Do = float(R[LM].mean())
    A = (Df - Do) / (0.5 * (Df + Do)) if (Df + Do) > 0 else np.nan
    Wf_all = float(np.where(LM, F, 0.0).sum())
    Wo_all = float(np.where(LM, R, 0.0).sum())
    xf = np.array([np.sum(np.where(LM, F, 0.0) * XX), np.sum(np.where(LM, F, 0.0) * YY)]) / Wf_all
    xo = np.array([np.sum(np.where(LM, R, 0.0) * XX), np.sum(np.where(LM, R, 0.0) * YY)]) / Wo_all
    L1 = float(np.hypot(*(xf - xo))) / D_DIAG
    Wf = pf['Rn'].sum(); Wo = pr['Rn'].sum()
    rf = np.sum(pf['Rn'] * np.hypot(pf['cx'] - xf[0], pf['cy'] - xf[1])) / Wf
    ro = np.sum(pr['Rn'] * np.hypot(pr['cx'] - xo[0], pr['cy'] - xo[1])) / Wo
    L2 = 2.0 * abs(rf - ro) / D_DIAG
    return dict(S=float(S), A=float(A), L1=float(L1), L2=float(L2), L=float(L1 + L2),
                nobj=int(nf), maxarea=float(pf['area'].max() / NLAND), V=float(Vf),
                cxm=float(xf[0]), cym=float(xf[1]), cxo=float(xo[0]), cyo=float(xo[1]),
                r=float(rf), ro=float(ro), Vm=float(Vf), Vo=float(Vo))

LAGS = [1, 2, 4, 8, 16, 32]

def _var_pairs():
    out = []
    flat = np.arange(H * W).reshape(H, W)
    for h in LAGS:
        for ax in (0, 1):
            if ax == 0:
                ok = LM[:-h, :] & LM[h:, :]
                i1 = flat[:-h, :][ok]; i2 = flat[h:, :][ok]
            else:
                ok = LM[:, :-h] & LM[:, h:]
                i1 = flat[:, :-h][ok]; i2 = flat[:, h:][ok]
            out.append((i1, i2))
    return out

VP = _var_pairs()

def vario(G):
    gr = G.ravel()
    out = []
    for k, h in enumerate(LAGS):
        s = 0.0; n = 0
        for ax in (0, 1):
            i1, i2 = VP[2 * k + ax]
            d = gr[i1].astype(np.float64) - gr[i2].astype(np.float64)
            s += float(np.dot(d, d)); n += d.size
        out.append(s / (2.0 * n) if n else np.nan)
    return out

def nb_key(Tt, size):
    out = np.empty_like(Tt)
    for k in range(Tt.shape[0]):
        G = IA.to_grid(Tt[k]).astype(np.float64)
        m = np.isfinite(G)
        num = uniform_filter(np.where(m, G, 0.0), size, mode='constant')
        den = uniform_filter(m.astype(np.float64), size, mode='constant')
        out[k] = (num / np.maximum(den, 1e-9)).reshape(-1)[LID]
    return out

def nb_sum(Tt, size=3):
    """Surrounding-rainfall key: sum of the 3x3 neighborhood of each template member."""
    K = np.ones((size, size), np.float64)
    out = np.empty(Tt.shape, np.float64)
    for k in range(Tt.shape[0]):
        G = IA.to_grid(Tt[k]).astype(np.float64)
        G[~np.isfinite(G)] = 0.0
        out[k] = convolve(G, K, mode='constant', cval=0.0).reshape(-1)[LID]
    return out


def invert(order):
    rk = np.empty(order.shape, np.int16)
    np.put_along_axis(rk, order, np.arange(M, dtype=np.int16)[:, None], axis=0)
    return rk

def order_key(Tt, key, rnd):
    sec = np.where(Tt == 0.0, key, 0.0) + rnd * 1e-9
    return np.lexsort((sec, Tt), axis=0)

def main():
    t0 = time.time()
    print('grid %dx%d, land points %d (%.1f%%), diagonal %.0f km, %d members'
          % (H, W, NLAND, 100 * NLAND / (H * W), D_DIAG, len(MEM)), flush=True)
    print('%d days, threshold %s mm/day, windows %s cells (%.0f-%.0f km)'
          % (len(DAYS), THRS, SCALES, SCALES[0] * 5.57, SCALES[-1] * 5.57), flush=True)

    ACC = {}
    for t in DAYS:
        D = IA.gen2(t)
        o = np.asarray(D['o'], np.float64)
        yraw = np.asarray(D['y'], np.float32)
        ys = np.sort(yraw, axis=0)
        Tt = D['Tt']; Vp = D['Vp']
        rnd = np.random.default_rng(12345 + t).random(Tt.shape)

        rk = {}
        rk['rnd'] = invert(order_key(Tt, rnd, rnd))
        rk['vpd'] = invert(order_key(Tt, -Vp, rnd))
        rk['nbr'] = invert(order_key(Tt, nb_key(Tt, NB), rnd))
        rss = (Tt == 0.0).sum(0)
        ordz = np.argsort(np.where(Tt == 0.0, 0.0, 1e30), axis=0, kind='stable')
        rk_fix = invert(D['order_v'])
        vals = np.where(np.arange(M)[:, None] < rss[None, :],
                        np.arange(M)[:, None],
                        np.take_along_axis(rk_fix, ordz, axis=0)).astype(np.int16)
        np.put_along_axis(rk_fix, ordz, vals, axis=0)
        rk['fix'] = rk_fix
        del ordz, vals
        rk['scc'] = None

        OG = griddify(o)
        CO = {th: prep(OG >= th) for th in THRS}
        VO = vario(OG)
        v07 = OG[LM] > 0.1
        thr_obj = float(np.percentile(OG[LM][v07], 95)) if v07.sum() >= 100 else np.nan

        if t == DAYS[0]:
            chk = sal(OG, OG, thr_obj)
            f0, _ = fss_pair(CO, CO)
            print('  [check] obs against obs: S=%.1e A=%.1e L=%.1e; FSS all one: %s'
                  % (chk['S'], chk['A'], chk['L'],
                     all(abs(x - 1) < 1e-12 for r in f0.values() for x in r)), flush=True)

        print('\n=== t=%3d  %s | observed wet cells %.1f%% (>=0.2 mm), object threshold %.2f mm/day'
              % (t, IA.date_of(t), 100 * float((OG >= 0.2)[LM].mean()), thr_obj), flush=True)

        for arm in ('scc', 'fix', 'rnd', 'vpd', 'nbr'):
            fss = {th: [] for th in THRS}; sd = {th: [] for th in THRS}
            salr = []; nobj = []; mx = []; vr = []
            for m in MEM:
                F = griddify(yraw[m] if arm == 'scc' else ys[rk[arm][m], np.arange(IA.N)])
                CF = {th: prep(F >= th) for th in THRS}
                a, b = fss_pair(CF, CO)
                for th in THRS:
                    fss[th].append(a[th]); sd[th].append(b[th])
                vv = vario(F)
                vr.append([vv[i] / VO[i] if VO[i] > 0 else np.nan for i in range(len(LAGS))])
                s = sal(F, OG, thr_obj)
                if s is not None:
                    salr.append([s['S'], s['A'], s['L1'], s['L2'], s['L']])
                    nobj.append(s['nobj']); mx.append(s['maxarea'])
            row = dict(arm=arm, n=len(MEM),
                       nobj=float(np.mean(nobj)) if nobj else np.nan,
                       maxarea=float(np.mean(mx)) if mx else np.nan)
            if salr:
                sm = np.nanmean(np.array(salr), 0)
                row.update(S=float(sm[0]), A=float(sm[1]), L1=float(sm[2]),
                           L2=float(sm[3]), L=float(sm[4]))
            for th in THRS:
                row['fss_%g' % th] = [float(x) for x in np.nanmean(np.array(fss[th]), 0)]
                row['sd_%g' % th] = float(np.nanmean(sd[th]))
            row['varr'] = [float(x) for x in np.nanmean(np.array(vr), 0)]
            ACC.setdefault(arm, []).append(row)
            print('  %-4s S %+6.3f A %+6.3f L1 %.4f L2 %.4f | objects %5.0f largest %.1f%% | '
                  'FSS at 0.2 mm %s | variogram ratio %s'
                  % (arm, row.get('S', np.nan), row.get('A', np.nan),
                     row.get('L1', np.nan), row.get('L2', np.nan), row['nobj'],
                     100 * row['maxarea'], ' '.join('%.3f' % x for x in row['fss_0.2']),
                     ' '.join('%.2f' % x for x in row['varr'])),
                  flush=True)
        del D, ys, rk, OG, CO

    print('\n' + '=' * 110)
    print('summary (%d days x %d members; S and L closer to 0, FSS closer to 1)' % (len(DAYS), len(MEM)))
    hdr = '%-5s %7s %7s %7s %7s %8s %8s | ' % ('arm', 'S', 'A', 'L1', 'L2', 'objects', 'largest')
    hdr += ' '.join('F%g@%g' % (th, s) for th in THRS for s in SCALES)
    print(hdr)
    summ = {}
    for arm in ('scc', 'fix', 'rnd', 'vpd', 'nbr'):
        R = ACC[arm]
        g = lambda k: np.array([r.get(k, np.nan) for r in R], float)
        line = '%-5s %7.3f %7.3f %7.4f %7.4f %8.0f %8.1f | ' % (
            arm, np.nanmean(g('S')), np.nanmean(g('A')), np.nanmean(g('L1')),
            np.nanmean(g('L2')), np.nanmean(g('nobj')), 100 * np.nanmean(g('maxarea')))
        line += ' '.join('%.2f' % np.nanmean([r['fss_%g' % th][i] for r in R])
                         for th in THRS for i in range(len(SCALES)))
        print(line)
        summ[arm] = dict(S=float(np.nanmean(g('S'))), A=float(np.nanmean(g('A'))),
                         L1=float(np.nanmean(g('L1'))), L2=float(np.nanmean(g('L2'))),
                         nobj=float(np.nanmean(g('nobj'))),
                         maxarea=float(np.nanmean(g('maxarea'))),
                         fss={str(th): [float(x) for x in
                                        np.nanmean(np.array([r['fss_%g' % th] for r in R]), 0)]
                              for th in THRS},
                         sd={str(th): float(np.nanmean(g('sd_%g' % th))) for th in THRS},
                         varr=[float(x) for x in np.nanmean(np.array([r['varr'] for r in R]), 0)])

    print('\nvariogram gamma(h) / gamma_obs(h): 1.00 as observed, '
          'above one noisier than observed, below one smoother')
    print('  %-5s' % 'arm' + ''.join('%9s' % ('%d=%dkm' % (h, round(h * 5.57))) for h in LAGS))
    for arm in ('scc', 'fix', 'rnd', 'vpd', 'nbr'):
        print('  %-5s' % arm + ''.join('%9.2f' % x for x in summ[arm]['varr']))

    print('\npaired difference against VPD by day (mean +/- 1 s.e.)')
    for key, lab in (('S', 'S'), ('L1', 'L1'), ('L2', 'L2'), ('nobj', 'objects')):
        s = '  %-6s' % lab
        for arm in ('scc', 'fix', 'rnd', 'nbr'):
            a = np.array([r.get(key, np.nan) for r in ACC[arm]], float)
            b = np.array([r.get(key, np.nan) for r in ACC['vpd']], float)
            d = a - b; d = d[np.isfinite(d)]
            s += '   %s %+8.3f±%.3f' % (arm, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
        print(s)
    print('\n  FSS at 0.2 mm (window 33 cells = 180 km)')
    for arm in ('scc', 'fix', 'rnd', 'nbr'):
        a = np.array([r['fss_0.2'][-1] for r in ACC[arm]])
        b = np.array([r['fss_0.2'][-1] for r in ACC['vpd']])
        d = a - b; d = d[np.isfinite(d)]
        print('    %-4s against VPD %+.4f +/- %.4f' % (arm, d.mean(), d.std(ddof=1) / np.sqrt(len(d))))

    print('\nfinished in %.1f min' % ((time.time() - t0) / 60), flush=True)
    json.dump(dict(days=[IA.date_of(t) for t in DAYS], thr=THRS, scales=SCALES,
                   km=[s * 5.57 for s in SCALES], mem=MEM, summary=summ, per_day=ACC),
              open(os.path.join(config.WORK_DIR, 'spatial_scores.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

if __name__ == '__main__':
    main()
