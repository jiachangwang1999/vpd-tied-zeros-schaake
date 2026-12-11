# -*- coding: utf-8 -*-
"""
Fields of one test day, with the isolated and the over-zeroed cells labeled.

gen2(t) returns the calibrated members of test day t together with the two
ordered versions the paper compares: the Schaake shuffle with the tied zeros
ordered at random, and with them ordered by the vapor pressure deficit of
the template day. A wet member-cell is isolated when none of its eight
neighbors is wet in the same member; a cell is over-zeroed when the
template holds zero there and the output is wet.

to_grid() puts a vector of land points back on the 0.05 degree grid.
"""
import os, sys, json

import datetime as dt
import numpy as np
from scipy.ndimage import minimum_filter, convolve
from scipy.special import ndtr, ndtri

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import ensemble_data as GX
import seasonal_calibration as F

la, lo, N, NMEM = GX.la, GX.lo, GX.N, GX.NMEM
ai, aj, I0, J0 = GX.ai, GX.aj, GX.I0, GX.J0
H, W = GX.H, GX.W
LID = (ai - I0) * W + (aj - J0)
LANDM = np.zeros(H * W, bool); LANDM[LID] = True
LANDM = LANDM.reshape(H, W)

def gen2(t):
    wc_f = float(F.Z_FC) ** GX.LAM_F
    rng = np.random.default_rng(GX.SEED + t)
    k = int(GX.mon[t]); kk = k - 1
    o = np.asarray(GX.obs[t], np.float64)
    fc_t = np.asarray(GX.fc[t], np.float64)
    f = F.pw_fwd(fc_t.copy(), GX.LAM_F)
    mf = GX.MF[kk]; sf = GX.SF[kk]; rr = GX.RHO
    mo_t = GX.muo[kk]; so_t = GX.sdo[kk]
    np.minimum(f, mf + sf * ndtri(F.PEXT), out=f)
    low = f <= wc_f
    if low.any():
        u = rng.random(int(low.sum())) * np.maximum(ndtr((wc_f - mf[low]) / sf[low]), 1e-12)
        f[low] = mf[low] + sf[low] * ndtri(np.maximum(u, 1e-12))
    mu_c = mo_t + rr * (so_t / sf) * (f - mf)
    sd_c = so_t * np.sqrt(np.maximum(1.0 - rr ** 2, 0.0))
    y = F.pw_inv(mu_c[None, :] + sd_c[None, :] * rng.normal(size=(NMEM, N)), GX.LAM_O)
    np.maximum(y, 0.0, out=y)
    ys = np.sort(y, axis=0)

    Pn, Vn = GX.pool(k)
    rng2 = np.random.default_rng(GX.SEED + t + 777)
    oi = rng2.choice(Pn.shape[0], size=NMEM, replace=False)
    Tt = np.asarray(Pn[oi], np.float64)
    Vp = np.asarray(Vn[oi], np.float64)
    rnd = rng2.random((NMEM, N))

    order_n = np.argsort(Tt + rnd * 1e-6, axis=0, kind='stable')
    is0 = (Tt == 0.0)
    sec = np.where(is0, -Vp, 0.0) + rnd * 1e-9
    order_v = np.lexsort((sec, Tt), axis=0)

    ysh_n = np.empty_like(y); np.put_along_axis(ysh_n, order_n, ys, axis=0)
    ysh_v = np.empty_like(y); np.put_along_axis(ysh_v, order_v, ys, axis=0)
    return dict(o=o, fc=fc_t, y=y, ysn=ysh_n, ysv=ysh_v,
                m0=(ys == 0.0).sum(0), k0=is0.sum(0),
                order_n=order_n, order_v=order_v, Tt=Tt, Vp=Vp)

def to_grid(arr):
    V = np.full(H * W, np.nan, np.float32)
    V[LID] = np.asarray(arr, np.float32)
    return V.reshape(H, W)

def iso_mask(M, thr=0.2):
    wet = np.isfinite(M) & (M >= thr)
    land = np.isfinite(M)
    ones = np.ones((3, 3), np.int16)
    w8 = convolve(wet.astype(np.int16), ones, mode='constant', cval=0) - wet.astype(np.int16)
    l8 = convolve(land.astype(np.int16), ones, mode='constant', cval=0) - land.astype(np.int16)
    return wet & (w8 == 0) & (l8 >= 4)

def date_of(t):
    return (dt.date(2024, 1, 1) + dt.timedelta(days=t)).isoformat()

def main():
    DAYS = [(dt.date(2024, m, d) - dt.date(2024, 1, 1)).days
            for (m, d) in ((3, 28), (6, 1), (12, 9))]

    out = dict(meta=dict(days=[date_of(t) for t in DAYS], t=DAYS,
                         thr_mm=0.2, nmem=NMEM, nland=int(N)))

    for t in DAYS:
        print('=' * 70, flush=True)
        print('t=%d  %s' % (t, date_of(t)), flush=True)
        D = gen2(t)
        o, ys, ysn, ysv, m0, k0 = D['o'], D['y'], D['ysn'], D['ysv'], D['m0'], D['k0']

        nw = (ys > 0).sum(0)
        i1 = float(max(np.abs((ysn > 0).sum(0) - nw).max(),
                       np.abs((ysv > 0).sum(0) - nw).max()))
        i2 = float(max(np.abs((ysn > 0).any(0).astype(np.int8)
                              - (ys > 0).any(0).astype(np.int8)).max(),
                       np.abs((ysv > 0).any(0).astype(np.int8)
                              - (ys > 0).any(0).astype(np.int8)).max()))

        m0g = to_grid(m0)
        m0fill = np.where(np.isfinite(m0g), m0g, 50.0)
        mn_nb = minimum_filter(m0fill, size=3)
        nb_sum = convolve(m0fill, np.ones((3, 3)), mode='constant', cval=50.0) - m0fill
        m0grad = np.abs(m0fill - nb_sum / 8.0)

        rec = dict(I1_max_nonzero_member_diff=i1,
                   I2_max_anywet_diff=i2,
                   n_cell_possible=int((m0 < 50).sum()),
                   wet_frac_possible=float((m0 < 50).mean()),
                   nwet_per_member=float((50 - m0).sum() / NMEM),
                   obs_wet_n=int((o >= 0.2).sum()),
                   nwet_over_obs=float((50 - m0).sum() / NMEM / max((o >= 0.2).sum(), 1)),
                   frac_cell_m0_zero=float((m0 == 0).mean()),
                   frac_cell_m0_full=float((m0 == 50).mean()),
                   frac_cell_vpd_active=float((k0 > m0).mean()),
                   frac_cell_vpd_none=float((k0 <= m0).mean()))

        for arm, Y in (('SCC', ys), ('SS_new', ysn), ('SS_VPD', ysv)):
            iso_cnt = 0
            A = B = 0
            vals = []
            m0hit = []
            ghit = []
            gall = []
            for m in range(NMEM):
                Mg = to_grid(Y[m])
                iso = iso_mask(Mg)
                wetm = np.isfinite(Mg) & (Mg >= 0.2)
                k = int(iso.sum())
                if k:
                    iso_cnt += k
                    vals.append(Mg[iso])
                    m0hit.append(m0g[iso])
                    ghit.append(m0grad[iso])
                    allDry = (mn_nb[iso] >= 50.0)
                    A += int(allDry.sum()); B += int((~allDry).sum())
                wetgrad = m0grad[wetm]
                gall.append(wetgrad[::200])
            v = np.concatenate(vals) if vals else np.array([np.nan])
            mh = np.concatenate(m0hit) if m0hit else np.array([np.nan])
            rec[arm] = dict(
                iso_per_member=iso_cnt / NMEM,
                iso_total=iso_cnt,
                clsA_upstream=float(A / max(iso_cnt, 1)),
                clsB_shuffle=float(B / max(iso_cnt, 1)),
                val_p50=float(np.percentile(v, 50)),
                val_p90=float(np.percentile(v, 90)),
                val_max=float(np.max(v)),
                val_frac_lt_0p5=float(np.mean(v < 0.5)),
                m0_p50=float(np.percentile(mh, 50)),
                m0_frac_zero=float(np.mean(mh == 0)),
                m0_frac_ge40=float(np.mean(mh >= 40)),
                grad_iso_p50=float(np.percentile(np.concatenate(ghit), 50)) if ghit else float('nan'),
                grad_allwet_p50=float(np.percentile(np.concatenate(gall), 50)) if gall else float('nan'),
            )
            print('  %-7s isolated per member %6.1f | A isolated upstream %4.1f%%  B misplaced %4.1f%% | '
                  'value p50 %.2f p90 %.2f max %.1f, below 0.5 mm %.0f%%'
                  % (arm, rec[arm]['iso_per_member'], 100 * rec[arm]['clsA_upstream'],
                     100 * rec[arm]['clsB_shuffle'], rec[arm]['val_p50'],
                     rec[arm]['val_p90'], rec[arm]['val_max'],
                     100 * rec[arm]['val_frac_lt_0p5']), flush=True)
            print('          cell m0 median %.0f | m0==0 (VPD inactive) %.1f%% | m0>=40 %.1f%% '
                  '| jump in the m0 profile: isolated %.1f vs all wet %.1f'
                  % (rec[arm]['m0_p50'], 100 * rec[arm]['m0_frac_zero'],
                     100 * rec[arm]['m0_frac_ge40'],
                     rec[arm]['grad_iso_p50'], rec[arm]['grad_allwet_p50']), flush=True)

        poss = (m0g < 50) & LANDM
        ones = np.ones((3, 3), np.int16)
        p8 = convolve(poss.astype(np.int16), ones, mode='constant', cval=0) - poss.astype(np.int16)
        p_iso = poss & (p8 == 0)
        rec['poss_iso_frac'] = float(p_iso.sum() / max(poss.sum(), 1))
        rec['poss_n'] = int(poss.sum())
        rec['poss_iso_n'] = int(p_iso.sum())
        print('  calibration layer: cells that can be wet %d (%.1f%%), of which %d (%.2f%%) have no wet neighbor'
              % (rec['poss_n'], 100 * rec['wet_frac_possible'],
                 rec['poss_iso_n'], 100 * rec['poss_iso_frac']), flush=True)
        print('  yield: wet cells per member %.0f against %d observed = %.1f times'
              % (rec['nwet_per_member'], rec['obs_wet_n'], rec['nwet_over_obs']), flush=True)
        print('  where VPD can act: m0==0 (no zero) %.1f%% | m0==50 (all zero) %.1f%% | '
              'k0>m0 (ties to break) %.1f%% | k0<=m0 (nothing to order) %.1f%%'
              % (100 * rec['frac_cell_m0_zero'], 100 * rec['frac_cell_m0_full'],
                 100 * rec['frac_cell_vpd_active'], 100 * rec['frac_cell_vpd_none']), flush=True)
        print('  identity I1 max deviation %.0f, I2 max deviation %.0f' % (i1, i2), flush=True)
        out['t%d' % t] = rec

    p = os.path.join(config.WORK_DIR, 'isolated_attribution.json')
    with open(p, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('\nsaved', p)

if __name__ == '__main__':
    main()
