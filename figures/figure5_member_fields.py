# -*- coding: utf-8 -*-
"""
Figure 5. One member's field on four days under the two orderings.

Rows: the whole domain under the random ordering, the window under the
random ordering, the window under the VPD ordering, and the whole domain
under the VPD ordering. Columns: four days at the 100th, 75th, 50th and
25th percentile of the daily domain mean of observed rainfall.

Usage: python figure5_member_fields.py
"""
import os
import sys
import json
import datetime as dt

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D
from scipy.ndimage import convolve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA
import spatial_indices as SA

HERE = os.path.dirname(os.path.abspath(__file__))
H, W = IA.H, IA.W
AW = int(os.environ.get('AW', 20))
THR = 0.0
_K = np.ones((3, 3), np.int16)

PICK = json.load(open(os.path.join(HERE, 'picks', 'pick20.json')))
_OQ = json.load(open(os.path.join(HERE, 'picks', 'obs_q.json')))['picks']
for _p, _o in zip(PICK, _OQ):
    _p['q'], _p['mm'] = _o['q'], _o['mm']

def build(t):
    D = IA.gen2(t)
    ys = np.sort(np.asarray(D['y'], np.float32), axis=0)
    Tt = np.asarray(D['Tt'], np.float32)
    Vp = np.asarray(D['Vp'], np.float32)
    rnd = np.random.default_rng(12345 + t).random(Tt.shape)
    od = {'rnd': SA.order_key(Tt, rnd, rnd), 'vpd': SA.order_key(Tt, -Vp, rnd)}
    out = {}
    for a in od:
        A = np.empty_like(ys)
        np.put_along_axis(A, od[a], ys, axis=0)
        out[a] = A
    return out

def grid(v, fill=np.nan):
    G = np.full(H * W, fill, np.float64)
    G[IA.LID] = v
    return G.reshape(H, W)

def iso3(A):
    wet = np.zeros((A.shape[0], H * W), bool)
    wet[:, IA.LID] = A > THR
    wet = wet.reshape(-1, H, W)
    out = np.empty_like(wet)
    for k in range(wet.shape[0]):
        out[k] = wet[k] & (convolve(wet[k].astype(np.int16), _K,
                                    mode='constant', cval=0) - wet[k] == 0)
    return out

CLC = ['#EFE7D7', '#BCD3E6', '#9CBFDC', '#6F9FC7', '#4A82B4',
       '#2F6296', '#1D4770', '#12325A', '#0B1F3A']
CMR = ListedColormap(CLC)
BND = [-1e-9, 1e-12, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 1e9]
NOR = BoundaryNorm(BND, CMR.N)
C_ISO = '#E03131'
SEA = '#C8D3E2'
C_BOX = '#0B2545'

FS_HDR = 9.2
FS_MEM = 8.8
FS_ROW = 8.6
FS_ISO = 8.4
FS_TK = 7.6
FS_LEG = 8.0

H_R = 1.32
L_LAB = 0.36
GAP_C = 0.090
R_PAD = 0.085
FIGW = L_LAB + 4 * H_R + 3 * GAP_C + R_PAD

GAP_AB = 0.200
GAP_BC = 0.200
GAP_CD = 0.200
HDR_H = 0.180
TOP_PAD = 0.015
LEG_BLOCK = 0.530
FIGH = TOP_PAD + HDR_H + 4 * H_R + GAP_AB + GAP_BC + GAP_CD + LEG_BLOCK
print('FIGW %.2f FIGH %.2f' % (FIGW, FIGH))
fig = plt.figure(figsize=(FIGW, FIGH))
fig.patch.set_facecolor('white')

ISO_MS = max(3.4, 0.92 * (H_R / AW) * 72.0)
ISO_MW = 0.62
ISO_HALO = 0.24

D_LAT = 0.5 * ((W - 1) * 0.05 - (H - 1) * 0.05)
LAT_A_S = IA.I0 * 0.05 - 90.0
LAT_A_N = (H - 1 + IA.I0) * 0.05 - 90.0
LON_A_W = IA.J0 * 0.05 - 180.0
LON_A_E = (W - 1 + IA.J0) * 0.05 - 180.0
XA = np.linspace(LON_A_W - 0.025, LON_A_E + 0.025, W + 1)
YA = np.linspace(LAT_A_S - 0.025, LAT_A_N + 0.025, H + 1)

def box(x_left, y_top, w, h):
    ax = fig.add_axes([x_left / FIGW, (y_top - h) / FIGH, w / FIGW, h / FIGH])
    ax.set_facecolor('white')
    return ax

def ring(ax, r_, c_, xe, ye):
    xc = 0.5 * (xe[c_] + xe[c_ + 1])
    yc = 0.5 * (ye[r_] + ye[r_ + 1])
    ax.plot([xc], [yc], ls='none', marker='o', ms=ISO_MS, mfc='none',
            mec='#FFFFFF', mew=ISO_HALO, zorder=6)
    ax.plot([xc], [yc], ls='none', marker='o', ms=ISO_MS, mfc='none',
            mec=C_ISO, mew=ISO_MW, zorder=7)

Y_TOP = FIGH - TOP_PAD - HDR_H
Y_A = Y_TOP
Y_B = Y_A - H_R - GAP_AB
Y_C = Y_B - H_R - GAP_BC
Y_D = Y_C - H_R - GAP_CD
ROW_Y = [Y_A, Y_B, Y_C, Y_D]
ROWLAB = ['(a)  whole field, RND',
          '(b)  box, RND',
          '(c)  box, VPD',
          '(d)  whole field, VPD']

for n, p in enumerate(PICK):
    t, k = p['t'], p['mem']
    R0, C0 = p['R0'], p['C0']
    x0 = L_LAB + n * (H_R + GAP_C)
    A = build(t)
    I3r = iso3(A['rnd'])
    I3v = iso3(A['vpd'])
    sub = (slice(R0, R0 + AW), slice(C0, C0 + AW))

    FR = grid(A['rnd'][k])[sub]
    FV = grid(A['vpd'][k])[sub]
    ISB, ISD = I3r[k][sub], I3v[k][sub]
    NB_MAP_R, NB_MAP_V = int(I3r[k].sum()), int(I3v[k].sum())
    NB_BOX_R, NB_BOX_V = int(ISB.sum()), int(ISD.sum())

    lat_s = (R0 + IA.I0) * 0.05 - 90.0
    lat_n = (R0 + AW - 1 + IA.I0) * 0.05 - 90.0
    lon_w = (C0 + IA.J0) * 0.05 - 180.0
    lon_e = (C0 + AW - 1 + IA.J0) * 0.05 - 180.0
    XE = np.linspace(lon_w - 0.025, lon_e + 0.025, AW + 1)
    YE = np.linspace(lat_s - 0.025, lat_n + 0.025, AW + 1)
    nd = dt.date(2024, 1, 1) + dt.timedelta(days=t)

    fig.text((x0 + H_R / 2.0) / FIGW, (Y_A + 0.072) / FIGH,
             'P%d   %s' % (p['q'], nd.strftime('%d %b %Y')), ha='center',
             va='baseline', fontsize=FS_HDR, color='#111111')

    axes = []
    for j in range(4):
        ytop = ROW_Y[j]
        ax = box(x0, ytop, H_R, H_R)
        ax.set_xticks([]); ax.set_yticks([])
        axes.append(ax)

        if j in (0, 3):
            arr = grid(A['rnd'][k]) if j == 0 else grid(A['vpd'][k])
            ax.set_facecolor(SEA)
            Z = np.where(np.isfinite(arr), np.nan_to_num(arr, nan=0.0), np.nan)
            ax.imshow(Z, extent=[XA[0], XA[-1], YA[0], YA[-1]], origin='lower',
                      cmap=CMR, norm=NOR, interpolation='nearest')
            ax.add_patch(Rectangle((XE[0], YE[0]), XE[-1] - XE[0], YE[-1] - YE[0],
                                   fill=False, ec=C_BOX, lw=1.05, zorder=6))
            ax.set_xlim(XA[0], XA[-1])
            ax.set_ylim(YA[0] - D_LAT, YA[-1] + D_LAT)
            ax.set_yticks([])
        else:
            arr = FR if j == 1 else FV
            iso_ = ISB if j == 1 else ISD
            _gl = float(os.environ.get('GRIDLW', 0.40))
            if _gl <= 0.02:
                ax.imshow(arr, extent=[XE[0], XE[-1], YE[0], YE[-1]],
                          origin='lower', cmap=CMR, norm=NOR,
                          interpolation='nearest')
            else:
                ax.pcolormesh(XE, YE, arr, cmap=CMR, norm=NOR, shading='flat',
                              edgecolors='#FFFFFF', linewidth=_gl,
                              antialiased=False)
                for r_, c_ in zip(*np.where(iso_)):
                    ring(ax, r_, c_, XE, YE)
            ax.set_xlim(XE[0], XE[-1]); ax.set_ylim(YE[0], YE[-1])
        ax.set_aspect('auto')
        for sp in ax.spines.values():
            sp.set_linewidth(.6); sp.set_color('#333333')

        niso = (NB_MAP_R if j == 0 else NB_BOX_R if j == 1
                else NB_BOX_V if j == 2 else NB_MAP_V)
        fig.text((x0 + H_R / 2.0) / FIGW, (ytop - H_R - 0.120) / FIGH,
                 'isolated  {:,}'.format(niso), ha='center', va='baseline',
                 fontsize=FS_ISO, color='#2A2A2A')

    axa, axb, axc, axd = axes
    for _xa, _xt in ((XE[0], 0.0), (XE[-1], 1.0)):
        fig.add_artist(ConnectionPatch(
            xyA=(_xa, YE[0]), coordsA=axa.transData,
            xyB=(_xt, 1.0), coordsB=axb.transAxes,
            ls=(0, (2.8, 1.8)), lw=.45, color=C_BOX, alpha=.55,
            zorder=1.6, clip_on=False))
    for _xa, _xt in ((XE[0], 0.0), (XE[-1], 1.0)):
        fig.add_artist(ConnectionPatch(
            xyA=(_xa, YE[-1]), coordsA=axd.transData,
            xyB=(_xt, 0.0), coordsB=axc.transAxes,
            ls=(0, (2.8, 1.8)), lw=.45, color=C_BOX, alpha=.55,
            zorder=1.6, clip_on=False))

    _lr, _lc = np.unravel_index(IA.LID, (H, W))
    _in = (_lr >= R0) & (_lr < R0 + AW) & (_lc >= C0) & (_lc < C0 + AW)
    nr, nv = int((A['rnd'][:, _in] > 0).sum()), int((A['vpd'][:, _in] > 0).sum())
    print('%s m%-2d  box wet %d->%d eq=%s  iso box %d->%d  map %d->%d  (%.2f mm)'
          % (nd, k, nr, nv, nr == nv, NB_BOX_R, NB_BOX_V, NB_MAP_R, NB_MAP_V, p['mm']))
    del A, I3r, I3v

for j, s in enumerate(ROWLAB):
    yc = ROW_Y[j] - H_R / 2.0
    fig.text((L_LAB - 0.105) / FIGW, yc / FIGH, s, rotation=90,
             ha='center', va='center', fontsize=FS_ROW, color='#111111')

CB_W, CB_H = 1.72, 0.100
LEG_W = 0.90
UN_W = 0.56
TOT_W = UN_W + 0.14 + CB_W + 0.16 + LEG_W
CB_X = (FIGW - TOT_W) / 2.0 + UN_W + 0.14
CB_Y = 0.196
cax = fig.add_axes([CB_X / FIGW, CB_Y / FIGH, CB_W / FIGW, CB_H / FIGH])
cax.imshow(np.arange(9).reshape(1, -1), aspect='auto', cmap=CMR,
           extent=[0, 9, 0, 1], interpolation='nearest')
cax.set_xlim(0, 9); cax.set_ylim(0, 1)
cax.set_yticks([])
cax.set_xticks([1, 3, 5, 6, 8])
cax.set_xticklabels(['0', '0.5', '2', '5', '25'])
cax.tick_params(axis='x', length=1.8, pad=1.5, width=.5, labelsize=FS_LEG - 0.4)
for _sp in cax.spines.values():
    _sp.set_linewidth(.45)
fig.text((CB_X - 0.120) / FIGW, (CB_Y + CB_H / 2.0) / FIGH,
         'rainfall (mm)', ha='right', va='center', fontsize=FS_LEG, color='#222')

if float(os.environ.get('GRIDLW', 0.40)) > 0.02:
    fig.legend(handles=[Line2D([], [], ls='none', marker='o', mfc='none', mec=C_ISO,
                               mew=1.3, ms=6.4, label='isolated wet cell')],
               frameon=False, fontsize=FS_LEG, ncol=1, loc='center left',
               handlelength=0.55, handletextpad=.30, borderaxespad=0.,
               bbox_to_anchor=((CB_X + CB_W + 0.16) / FIGW,
                               (CB_Y + CB_H / 2.0) / FIGH))

out = os.path.join(config.FIG_DIR, 'figure5_member_fields.png')
fig.savefig(out, dpi=300, facecolor='white')
print('saved', out, '%.2f x %.2f in' % (FIGW, FIGH))
