# -*- coding: utf-8 -*-
"""
Figure 4. Wet frequency against the VPD percentile of a cell.

(a) the twelve months and their equal-weight mean, over all days of the
template period; (b) the same construction restricted to the days on which
the cell itself recorded no rain, with the frequency of rain within one
degree on the vertical axis. Each percentile is drawn as a box that holds
the twelve monthly values.

Usage: python figure4_wet_frequency.py
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

A = json.load(open(os.path.join(config.WORK_DIR, 'vpd_wet_frequency.json'),
                    encoding='utf-8'))
B = json.load(open(os.path.join(config.WORK_DIR, 'vpd_dry_neighbors.json'),
                    encoding='utf-8'))

FS = 6.6
CAP_PAD = 0.115
TOP_PAD = 0.118
BOT_PAD = 0.545

SW, SH = 2.72, 1.86
L_PAD, GAP, R_PAD = 0.545, 0.605, 0.195
FIGW = L_PAD + SW + GAP + SW + R_PAD
FIGH = BOT_PAD + SH + CAP_PAD + TOP_PAD          # = 6.785 / 2.5727

C_TXT = '#14202E'
C_AX = '#5A6672'
C_MEAN = '#111111'

MON = [str(k) for k in range(1, 13)]
X = np.arange(1, 11)
XL, XR = 0.40, 10.60

PAL = [(('#2F5D8C'), '#C9D8E8'), ('#9C4A2F', '#EBCFC0')]

M1 = np.array([A['months'][m]['wet'] for m in MON])       # 12 x 10
M2 = np.array([B['months'][m]['p_nb8'] for m in MON])

fig = plt.figure(figsize=(FIGW, FIGH), facecolor='white')

def ax_at(x_left_in, y_top_in, w_in, h_in):
    return fig.add_axes([x_left_in / FIGW, (y_top_in - h_in) / FIGH,
                         w_in / FIGW, h_in / FIGH])

def panel(ax, mat, ylab, ymax, ystep, edge, fill):
    bp = ax.boxplot([mat[:, k] for k in range(mat.shape[1])],
                    positions=X, widths=0.50, whis=(0, 100), capwidths=0.26,
                    patch_artist=True, showfliers=False, manage_ticks=False,
                    boxprops=dict(facecolor=fill, edgecolor=edge,
                                  linewidth=0.75),
                    whiskerprops=dict(color=edge, linewidth=0.65),
                    capprops=dict(color=edge, linewidth=0.65),
                    medianprops=dict(linewidth=0),
                    zorder=3)

    m = mat.mean(0)
    ax.plot(X, m, color=C_MEAN, lw=1.45, zorder=6, clip_on=False,
            solid_capstyle='round')
    ax.plot(X, m, ls='none', marker='o', ms=2.3, mfc='white',
            mew=0.85, mec=C_MEAN, zorder=7, clip_on=False)

    ax.set_xlim(XL, XR)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%d%%' % round(v * 100)))
    ax.set_xticks(X)
    ax.set_xticklabels([str(k) for k in range(5, 100, 10)])
    ax.tick_params(axis='both', labelsize=FS - 0.5, length=2.0, width=0.55, pad=1.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(0.65)
        ax.spines[s].set_color(C_AX)
    ax.grid(axis='y', color='#E2E7EC', lw=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel('VPD percentile within cell  (%)', fontsize=FS - 0.4)
    ax.set_ylabel(ylab, fontsize=FS - 0.4)
    return m

def cap(x0_in, y_top_in, s, max_w_in):
    yb = y_top_in + CAP_PAD
    t = fig.text(x0_in / FIGW, yb / FIGH, s, ha='left', va='baseline',
                 fontsize=FS, color=C_TXT)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    if w > max_w_in + 1e-6:
        raise ValueError('caption %.3f in > %.3f in: %s' % (w, max_w_in, s))

X1 = L_PAD
X2 = L_PAD + SW + GAP
Y_TOP = FIGH - TOP_PAD - CAP_PAD

ax1 = ax_at(X1, Y_TOP, SW, SH)
ax2 = ax_at(X2, Y_TOP, SW, SH)

m1 = panel(ax1, M1, 'Frequency of rain', 0.90, 0.20, *PAL[0])
m2 = panel(ax2, M2, 'Frequency of rain in the 8 neighbors', 0.08, 0.02, *PAL[1])

cap(X1, Y_TOP, '(a)  All samples: frequency of rain vs VPD percentile',
    SW + GAP / 2)
cap(X2, Y_TOP, '(b)  No-rain samples: neighbor rain vs VPD percentile',
    SW + R_PAD - 0.02)

out = os.path.join(config.FIG_DIR, 'figure4_wet_frequency.png')
fig.savefig(out, dpi=300, facecolor='white')
print('->', out, '| %.3f x %.3f in | ratio %.4f' % (FIGW, FIGH, FIGW / FIGH))
print('   (a) %.3f -> %.3f | (b) %.3f -> %.3f' % (m1[0], m1[-1], m2[0], m2[-1]))
print('   (a) box heights  %s' % np.round(np.percentile(M1, 75, 0) - np.percentile(M1, 25, 0), 3))
print('   (a) full ranges  %s' % np.round(M1.max(0) - M1.min(0), 3))
