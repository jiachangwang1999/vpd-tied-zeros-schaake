# -*- coding: utf-8 -*-
"""
Figure 6. Change in the regional CRPS against observed block rainfall.

Upper panel: the change, in percent, of the surrounding-rainfall and VPD
orderings relative to the random ordering, for eight classes of observed
block rainfall. Lower band: the share of all blocks in each class. Blocks
are one degree and do not overlap.

Usage: python figure6_regional_crps.py [output.png]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

Z = np.load(os.path.join(config.WORK_DIR, 'block_scores.npz'))
N = 20

EDGES = [-1e-9, 1e-9, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 1e9]
LABELS = ['0', '0–0.5', '0.5–1', '1–2', '2–5', '5–10', '10–20', '>20']

obs = Z['obs%d' % N].ravel()
C = {a: Z['%s%d' % (a, N)].ravel() for a in ('rnd', 'trc', 'vpd')}
idx = np.digitize(obs, EDGES) - 1
tot = idx.size

frac, val = [], []
for k in range(len(LABELS)):
    sel = idx == k
    frac.append(sel.sum() / tot)
    val.append({a: float(C[a][sel].mean()) for a in C})
frac = np.array(frac)
pct_sr = np.array([100 * (v['trc'] - v['rnd']) / v['rnd'] for v in val])
pct_vp = np.array([100 * (v['vpd'] - v['rnd']) / v['rnd'] for v in val])

FS = 7.2
FIGW, FIGH = 5.30, 3.16
L, R, TOP, BOT = 0.98, 0.14, 0.10, 0.56
C_VPD, C_SR = '#0B2545', '#9C4A2F'
C_BAR, C_ZERO = '#C3D3E2', '#B9C3CC'
C_TXT, C_AX = '#14202E', '#55616D'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': FS,
    'axes.edgecolor': C_AX, 'axes.linewidth': 0.6,
    'xtick.color': C_AX, 'ytick.color': C_AX,
    'xtick.labelsize': FS, 'ytick.labelsize': FS,
    'text.color': C_TXT, 'axes.labelcolor': C_TXT,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.4, 'ytick.major.size': 2.4,
})

W = FIGW - L - R
HBAR = 0.52
HLINE = FIGH - TOP - BOT - HBAR
X = np.arange(len(LABELS))

fig = plt.figure(figsize=(FIGW, FIGH), facecolor='white')
axt = fig.add_axes([L / FIGW, BOT / FIGH, W / FIGW, HBAR / FIGH])
axb = fig.add_axes([L / FIGW, (BOT + HBAR) / FIGH, W / FIGW, HLINE / FIGH])

axt.set_facecolor('white')
axt.bar(X, frac * 100, width=0.60, color=C_BAR, lw=0.45, ec='white', zorder=2)
axt.set_ylim(0, 70)
axt.set_xlim(-0.6, len(LABELS) - 0.4)
axt.yaxis.set_major_locator(MultipleLocator(20))
axt.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '' if v < 1 else '%d' % round(v)))
axt.set_ylabel('share of\nblocks (%)', labelpad=4.2, linespacing=1.3)
axt.tick_params(axis='y', pad=1.8)
axt.set_xticks(X)
axt.set_xticklabels(LABELS)
axt.tick_params(axis='x', pad=3.0)
axt.set_xlabel('observed rainfall in the block (mm)', labelpad=2.6)

axb.set_facecolor('white')
axb.spines['bottom'].set_visible(False)
axb.set_xlim(-0.6, len(LABELS) - 0.4)
axb.tick_params(pad=2.0)
axb.axhline(0, color=C_ZERO, lw=0.5, ls=(0, (2.2, 2.4)), zorder=2)
h1, = axb.plot(X, pct_sr, color=C_SR, lw=0.95, ls=(0, (4.2, 1.7)), zorder=4,
               marker='s', ms=2.4, mfc='white', mew=0.75, clip_on=False,
               label='Surrounding rainfall')
h2, = axb.plot(X, pct_vp, color=C_VPD, lw=1.5, zorder=5,
               marker='o', ms=2.9, mfc='white', mew=0.85, clip_on=False,
               label='VPD')
axb.set_ylim(-33, 2.2)
axb.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%+d%%' % round(v)))
axb.set_xticks(X)
axb.set_xticklabels([])
axb.tick_params(axis='x', length=0, pad=1.4)
axb.set_ylabel('change in block CRPS\nrelative to Random', labelpad=3.4, linespacing=1.35)

leg = axb.legend(handles=[h2, h1], loc='lower right', frameon=False, fontsize=FS,
                 handlelength=1.9, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.3)
for t, c in zip(leg.get_texts(), (C_VPD, C_SR)):
    t.set_color(c)

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    config.FIG_DIR, 'figure6_regional_crps.png')
fig.savefig(out, dpi=300, facecolor='white')
print('saved', os.path.abspath(out))
