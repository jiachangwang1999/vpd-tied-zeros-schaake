# -*- coding: utf-8 -*-
"""
Figure 3. One day of one member, with the two kinds of anomalous position
marked: a green square for an over-zeroed cell, a red ring for an isolated
wet cell.
"""
import os
import sys
import datetime as dt

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, Patch, ConnectionPatch
from matplotlib.lines import Line2D
from scipy.ndimage import convolve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

import isolated_cells as IA
import spatial_indices as SA
import table1_contingency as O

H, W = IA.H, IA.W

T_DAY, MEM = 168, 36
AW = 19
R0, C0 = 356, 413
THR = 0.0
ARMS = ('rnd', 'trc', 'vpd')

def build(t, k):
    D = IA.gen2(t)
    ys = np.sort(np.asarray(D['y'], np.float32), axis=0)
    Tt = np.asarray(D['Tt'], np.float32)
    Vp = np.asarray(D['Vp'], np.float32)
    rnd = np.random.default_rng(12345 + t).random(Tt.shape)
    od = {'rnd': SA.order_key(Tt, rnd, rnd),
          'trc': SA.order_key(Tt, O.nbsum(Tt, 3), rnd),
          'vpd': SA.order_key(Tt, -Vp, rnd)}
    is0 = (Tt == 0.0)
    out = {}
    for a in ARMS:
        A = np.empty_like(ys)
        np.put_along_axis(A, od[a], ys, axis=0)
        f = A[k].copy()
        del A
        out[a] = dict(f=f, ov=(is0[k] & (f > 0.0)))
    return dict(out=out, m0=np.asarray(D['m0'], np.int16),
                k0=np.asarray(D['k0'], np.int16), tpl=Tt[k].copy())

def grid(v, fill=np.nan):
    G = np.full(H * W, fill, np.float64)
    G[IA.LID] = v
    return G.reshape(H, W)

i, j = np.unravel_index(IA.LID, (H, W))

D = build(T_DAY, MEM)
OV = D['out']
DATE = (dt.date(2024, 1, 1) + dt.timedelta(days=T_DAY)).isoformat()

LAT_S = (R0 + IA.I0) * 0.05 - 90.0
LAT_N = (R0 + AW - 1 + IA.I0) * 0.05 - 90.0
LON_W = (C0 + IA.J0) * 0.05 - 180.0
LON_E = (C0 + AW - 1 + IA.J0) * 0.05 - 180.0
XE = np.linspace(LON_W - 0.025, LON_E + 0.025, AW + 1)
YE = np.linspace(LAT_S - 0.025, LAT_N + 0.025, AW + 1)

LAT_A_S = IA.I0 * 0.05 - 90.0
LAT_A_N = (H - 1 + IA.I0) * 0.05 - 90.0
LON_A_W = IA.J0 * 0.05 - 180.0
LON_A_E = (W - 1 + IA.J0) * 0.05 - 180.0
XA = np.linspace(LON_A_W - 0.025, LON_A_E + 0.025, W + 1)
YA = np.linspace(LAT_A_S - 0.025, LAT_A_N + 0.025, H + 1)

def win(v, fill=np.nan):
    return grid(v, fill)[R0:R0 + AW, C0:C0 + AW]

_K = np.ones((3, 3), np.int16)
ISO = {}
for a in ARMS:
    Wt = np.zeros(H * W, bool)
    Wt[IA.LID] = OV[a]['f'] > THR
    Wt = Wt.reshape(H, W)
    nb = convolve(Wt.astype(np.int16), _K, mode='constant', cval=0) - Wt
    ISO[a] = (Wt & (nb == 0))

SUB = (slice(R0, R0 + AW), slice(C0, C0 + AW))
ISB = ISO['rnd'][SUB]
FR = win(OV['rnd']['f'])
OVB = win(OV['rnd']['ov'].astype(float), fill=0.0).astype(bool)
WETB = FR > THR
nA = int((OVB & ISB).sum())
nB = int((OVB & ~ISB).sum())
nC = int((~OVB & ISB).sum())
ST = dict(wet=int(WETB.sum()), ov=int(OVB.sum()), iso=int(ISB.sum()),
          A=nA, B=nB, C=nC, fr=nA / max(nA + nB + nC, 1),
          vpd_wet=int((win(OV['vpd']['f']) > THR).sum()),
          vpd_iso=int(ISO['vpd'][SUB].sum()),
          all_wet=int((grid(OV['rnd']['f']) > THR).sum()),
          all_iso=int(ISO['rnd'].sum()))

print('%s  member %d  window %.2f-%.2fS %.2f-%.2fE (%dx%d)'
      % (DATE, MEM, LAT_N, LAT_S, LON_W, LON_E, AW, AW))
print('  whole domain: %d wet, %d isolated' % (ST['all_wet'], ST['all_iso']))
print('  SS_RND  wet=%d over-zeroed=%d isolated=%d' % (ST['wet'], ST['ov'], ST['iso']))
print('  A(filled&iso)=%d  B(filled only)=%d  C(iso only)=%d  A share=%.2f'
      % (ST['A'], ST['B'], ST['C'], ST['fr']))
print('  SS_VPD  wet=%d isolated=%d' % (ST['vpd_wet'], ST['vpd_iso']))

CLC = ['#EFE7D7', '#C9D3DA', '#9CBFDC', '#6F9FC7', '#4A82B4',
       '#2F6296', '#1D4770', '#12325A', '#0B1F3A']
CMR = ListedColormap(CLC)
BND = [-1e-9, 1e-12, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 1e9]
NOR = BoundaryNorm(BND, CMR.N)
C_OVL = '#EFE7D7'
C_OV = os.environ.get('OV_COLOR', '#8FCC9C')   # binary color of panel (c)
C_ISO = '#E03131'                              # isolated wet cells, bright red
ISO_MS, ISO_MW = 3.6, 1.05
ISO_HALO = 1.2
SEA = '#C8D3E2'                                # ocean away from land
C_SEA = SEA
C_BOX = '#0B2545'

#
SPAN_LAT = LAT_A_N - LAT_A_S              # 33.6°
SPAN_LON = LON_A_E - LON_A_W              # 40.2°

H_S = 1.84
W_A = H_S
D_LAT = 0.5 * (SPAN_LON - SPAN_LAT)
L_PAD = 0.55
GAP = 0.44
R_PAD = 0.24
FIGW = L_PAD + W_A + GAP + H_S + GAP + H_S + R_PAD

X_A = L_PAD
X_B = X_A + W_A + GAP
X_C = X_B + H_S + GAP

TICK_H = 0.12
AXL_GAP = 0.07
XBELOW = TICK_H + AXL_GAP + 0.03
CAP_LH = 0.130
CAP_PAD = 0.050
TOP_PAD = 0.16
LEG_H = 0.315
BOT_PAD = 0.075

_y_leg = BOT_PAD
_y_bot = _y_leg + LEG_H + XBELOW
_y_top = _y_bot + H_S
FIGH = _y_top + CAP_PAD + 2 * CAP_LH + TOP_PAD          # ≈ 2.80 in
print('layout: H_S %.3f W_A %.3f FIGW %.3f FIGH %.3f | x_a %.3f x_b %.3f x_c %.3f '
      '| y_top %.3f y_bot %.3f y_leg %.3f'
      % (H_S, W_A, FIGW, FIGH, X_A, X_B, X_C, _y_top, _y_bot, _y_leg))
fig = plt.figure(figsize=(FIGW, FIGH))
fig.patch.set_facecolor('white')

def box(x_left, y_top, w, h):
    ax = fig.add_axes([x_left / FIGW, (y_top - h) / FIGH, w / FIGW, h / FIGH])
    ax.set_facecolor('white')
    ax._y_top_in = y_top
    ax._x0_in = x_left
    ax._w_in = w
    ax._h_in = h
    return ax

def place_axes_labels(ax):
    yb = ax._y_top_in - ax._h_in - XBELOW
    fig.text((ax._x0_in + ax._w_in / 2.0) / FIGW, yb / FIGH, 'Longitude (° E)',
             ha='center', va='baseline', fontsize=6.4, color='#222222')
    ax.set_xlabel('')
    ax.tick_params(axis='x', pad=1.2, length=1.8)

def fnum(n):
    return format(int(n), ',').replace(',', ' ')

def cap(xc_in, y_top, lines):
    yb = y_top + CAP_PAD + (len(lines) - 1) * CAP_LH
    for n, s in enumerate(lines):
        yy = (yb - n * CAP_LH) / FIGH
        if not (0.02 <= yy <= 0.98):
            raise ValueError('caption anchor %.3f in out of canvas (%.2f in)' % (yy * FIGH, FIGH))
        fig.text(xc_in / FIGW, yy, s, ha='center', va='baseline',
                 fontsize=6.6, color='#222222')

def ring(ax, r_, c_, halo=None):
    xc = 0.5 * (XE[c_] + XE[c_ + 1])
    yc = 0.5 * (YE[r_] + YE[r_ + 1])
    if halo is None:
        halo = ISO_HALO
    ax.plot([xc], [yc], ls='none', marker='o', ms=ISO_MS, mfc='none',
            mec='#FFFFFF', mew=halo, zorder=6)
    ax.plot([xc], [yc], ls='none', marker='o', ms=ISO_MS, mfc='none',
            mec=C_ISO, mew=ISO_MW, zorder=7)

ax_a = box(X_A, _y_top, W_A, H_S)
place_axes_labels(ax_a)
cap(X_A + W_A / 2.0, _y_top, [
    '(a)  SS$_{\\mathrm{RND}}$, member %d, %s' % (MEM, DATE),
    'post-processed daily rainfall',
    '%s wet cells, %s isolated' % (fnum(ST['all_wet']), fnum(ST['all_iso'])),
])
ax_a.set_facecolor(C_SEA)
Ga = grid(OV['rnd']['f'])
Z = np.where(np.isfinite(Ga), np.nan_to_num(Ga, nan=0.0), np.nan)
ax_a.imshow(Z, extent=[XA[0], XA[-1], YA[0], YA[-1]], origin='lower',
            cmap=CMR, norm=NOR, interpolation='nearest')
ax_a.add_patch(Rectangle((XE[0], YE[0]), XE[-1] - XE[0], YE[-1] - YE[0],
                         fill=False, ec=C_BOX, lw=1.05, zorder=6))
ax_a.set_xlim(XA[0], XA[-1])
ax_a.set_ylim(YA[0] - D_LAT, YA[-1] + D_LAT)
ax_a.set_aspect('auto')
ax_a.set_ylabel('Latitude (° S)', fontsize=6.4, labelpad=2.5)
ax_a.set_xticks(np.arange(115, 156, 5))
ax_a.set_xticklabels(['%d' % v for v in np.arange(115, 156, 5)], fontsize=6.0)
ax_a.set_yticks(np.arange(-40, -9, 5))
ax_a.set_yticklabels(['%d' % -v for v in np.arange(-40, -9, 5)], fontsize=6.0)
ax_a.tick_params(length=2.2, pad=1.5, width=.6)

ax_b = box(X_B, _y_top, H_S, H_S)
place_axes_labels(ax_b)
cap(X_B + H_S / 2.0, _y_top, [
    '(b)  Isolated wet cells in the box',
    '%d cells, red ring' % ST['iso'],
    'out of %d wet cells' % ST['wet'],
])
ax_b.pcolormesh(XE, YE, FR, cmap=CMR, norm=NOR, shading='flat',
                edgecolors='#FFFFFF', linewidth=.55, antialiased=False)
for r_, c_ in zip(*np.where(ISB)):
    ring(ax_b, r_, c_)
ax_b.set_xlim(XE[0], XE[-1]); ax_b.set_ylim(YE[0], YE[-1])
ax_b.set_aspect('auto')
ax_b.set_xticks(np.linspace(LON_W, LON_E, 4))
ax_b.set_yticks(np.linspace(LAT_S, LAT_N, 4))
ax_b.set_xticklabels(['%.1f' % v for v in ax_b.get_xticks()], fontsize=6.0)
ax_b.set_yticklabels(['%.1f' % v for v in ax_b.get_yticks()], fontsize=6.0)
ax_b.tick_params(length=1.8, pad=1.2, width=.6)
ax_b.set_ylabel('Latitude (° S)', fontsize=6.4, labelpad=2.5)

ax_c = box(X_C, _y_top, H_S, H_S)
place_axes_labels(ax_c)
cap(X_C + H_S / 2.0, _y_top, [
    '(c)  Over-zeroed and isolated wet cells',
    'green = over-zeroed,  ring = isolated',
    'both %d    green only %d    ring only %d' % (ST['A'], ST['B'], ST['C']),
])
ax_c.pcolormesh(XE, YE, OVB.astype(float),
                cmap=ListedColormap([C_OVL, C_OV]), vmin=-.5, vmax=1.5,
                shading='flat', edgecolors='#FFFFFF', linewidth=.55,
                antialiased=False)
for r_, c_ in zip(*np.where(ISB)):
    ring(ax_c, r_, c_, halo=0.4)
ax_c.set_xlim(XE[0], XE[-1]); ax_c.set_ylim(YE[0], YE[-1])
ax_c.set_aspect('auto')
ax_c.set_xticks(ax_b.get_xticks()); ax_c.set_yticks(ax_b.get_yticks())
ax_c.set_xticklabels(['%.1f' % v for v in ax_b.get_xticks()], fontsize=6.0)
ax_c.set_yticklabels(['%.1f' % v for v in ax_b.get_yticks()], fontsize=6.0)
ax_c.tick_params(length=1.8, pad=1.2, width=.6)
ax_c.set_ylabel('Latitude (° S)', fontsize=6.4, labelpad=2.5)

for _ya, _yb in ((YE[-1], YE[-1]), (YE[0], YE[0])):
    fig.add_artist(ConnectionPatch(
        xyA=(XE[-1], _ya), coordsA=ax_a.transData,
        xyB=(XE[0], _yb), coordsB=ax_b.transData,
        ls=(0, (3.4, 2.4)), lw=.55, color=C_BOX,
        zorder=10, clip_on=False))

CB_X, CB_W = 1.20, 2.35
CB_Y, CB_H = 0.165, 0.088
cax = fig.add_axes([CB_X / FIGW, CB_Y / FIGH, CB_W / FIGW, CB_H / FIGH])
cax.imshow(np.arange(9).reshape(1, -1), aspect='auto', cmap=CMR,
           extent=[0, 9, 0, 1], interpolation='nearest')
cax.set_xlim(0, 9); cax.set_ylim(0, 1)
cax.set_yticks([])
cax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
cax.set_xticklabels(['0', '0.1', '0.5', '1', '2', '5', '10', '25'])
cax.tick_params(axis='x', length=1.6, pad=1.4, width=.5, labelsize=5.8)
for _sp in cax.spines.values():
    _sp.set_linewidth(.45)
fig.text((CB_X + CB_W / 2.0) / FIGW, (CB_Y + CB_H + 0.038) / FIGH,
         'rainfall (mm)', ha='center', va='baseline',
         fontsize=5.9, color='#222222')

fig.legend(handles=[
    Patch(fc=C_OV, ec='#B9B9B9', lw=.4, label='over-zeroed cell'),
    Line2D([], [], ls='none', marker='o', mfc='none', mec=C_ISO,
           mew=1.3, ms=4.6, label='isolated wet cell'),
], frameon=False, fontsize=6.1, ncol=2, loc='center left',
    handlelength=0.78, handleheight=1.0, columnspacing=1.15,
    handletextpad=.34, borderaxespad=0.,
    bbox_to_anchor=(3.90 / FIGW, (CB_Y + CB_H / 2.0) / FIGH))

out = os.path.join(config.FIG_DIR, 'figure3_field_enlargement.png')
fig.savefig(out, dpi=300, facecolor='white')
print('saved', out, '  figsize %.2f x %.2f in' % (FIGW, FIGH))
