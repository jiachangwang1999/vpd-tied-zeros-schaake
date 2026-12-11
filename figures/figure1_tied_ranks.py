# -*- coding: utf-8 -*-
"""
Figure 1. The tied ranks at one grid cell.

Draws one cell of all M members: the template column with its T0 zeros, the
calibrated marginal with its C0 zeros, and the over-zeroed segment between
them, which is the part of the marginal that the template can no longer
order. Bar widths are schematic.

Usage: python figure1_tied_ranks.py
"""
import os
import sys
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

C_0 = '#E8A33D'          # 0
E_0 = '#B0741E'
C_1 = '#7BA5D4'          # positive
E_1 = '#3B6795'
T_1 = '#122C46'          # text on the blue cells
C_OV = '#8FCC9C'         # over-zeroed, same green as in Figures 3 and the table
E_OV = '#4A8055'
T_OV = '#2C5535'
C_TXT = '#111111'
C_SUB = '#4E4E4E'
C_GUIDE = '#9E9E9E'

FIGW, FIGH = 7.40, 2.22
DPI = 300
W_CELL = 0.360
X_RIGHT = 16.50
LAB_GAP = 0.18
LAB_PAD = 0.10

FS_LAB = 9.8
FS_BR = 8.6
FS_CELL = 7.9
FS_OV = 11.2
FS_ELL = 14.0
FS_LEG = 9.2
FS_TOP = 8.8

XT0, XF0, XM = 10, 5, 16
H = 0.34
NB = 5

YC_A, YC_B, YC_C = 2.06, 1.30, 0.50

fig = plt.figure(figsize=(FIGW, FIGH), dpi=DPI)
ax = fig.add_axes([0.0, 0.150, 1.0, 0.840])
ax.set_xlim(-4.05, 16.50)
ax.set_ylim(0.02, 2.52)
ax.axis('off')

def cell(x, y0, fc, ec, dashed=False, txt=None, tc=C_TXT, fs=FS_CELL, w=1.0,
         bold=False):
    ax.add_patch(Rectangle((x, y0), w, H, facecolor=fc, edgecolor=ec,
                           linewidth=0.42 if dashed else 0.34,
                           linestyle=(0, (1.6, 1.5)) if dashed else 'solid',
                           zorder=3))
    if txt:
        ax.text(x + w / 2, y0 + H / 2, txt, ha='center', va='center',
                fontsize=fs, color=tc, zorder=4,
                fontweight='bold' if bold else 'normal')

def brace(x0, x1, ytop, ybot, label, color, gap=4.4):
    xm = (x0 + x1) / 2.0
    g = min(gap, (x1 - x0) * 0.70)
    ax.plot([x0, xm - g / 2], [ytop, ytop], color=color, lw=.65,
            solid_capstyle='butt', zorder=2)
    ax.plot([xm + g / 2, x1], [ytop, ytop], color=color, lw=.65,
            solid_capstyle='butt', zorder=2)
    for xv in (x0, x1):
        ax.plot([xv, xv], [ybot, ytop], color=color, lw=.65, zorder=2)
    ax.text(xm, ytop, label, ha='center', va='center',
            fontsize=FS_BR, color=color, zorder=5,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.8))

def zero_cells(x0, x1, y0, holes):
    for i in range(x0, x1):
        if i in holes:
            cell(i, y0, C_0, 'white', txt='\u22ef', tc='#111111', fs=FS_ELL, bold=True)
        else:
            cell(i, y0, C_0, 'white')

def pos_cells(x0, n, y0, ordered):
    for k in range(n):
        lab = (r'$T_0\!+\!%d$' % (k + 1)) if ordered else None
        cell(x0 + k, y0, C_1, 'white', txt=lab, tc=T_1)

def ov_cells(x0, n, y0):
    mid = n // 2
    for k in range(n):
        if k == mid:
            cell(x0 + k, y0, C_1, 'white', txt='\u22ef', tc='#111111', fs=FS_ELL, bold=True)
        else:
            cell(x0 + k, y0, C_1, 'white')

y0a = YC_A - H / 2
zero_cells(0, XT0, y0a, holes=(2, 7))
pos_cells(XT0, NB, y0a, True)
cell(XM - 1, y0a, C_1, 'white', txt='\u22ef', tc='#111111', fs=FS_ELL, bold=True)

brace(0, XT0, y0a + H + 0.095, y0a + H + 0.020,
      r'$T_0$ zeros, no order', E_0)
brace(XT0, XM, y0a + H + 0.095, y0a + H + 0.020,
      r'$M-T_0$ positive, ordered', E_1)

y0b = YC_B - H / 2
zero_cells(0, XF0, y0b, holes=(2,))
ov_cells(XF0, XT0 - XF0, y0b)
pos_cells(XT0, NB, y0b, True)
cell(XM - 1, y0b, C_1, 'white', txt='\u22ef', tc='#111111', fs=FS_ELL, bold=True)

brace(0, XF0, y0b + H + 0.095, y0b + H + 0.020,
      r'$C_0$ zeros, no order needed', E_0)
brace(XF0, XT0, y0b + H + 0.095, y0b + H + 0.020,
      r'no order available', E_1)
brace(XT0, XM, y0b + H + 0.095, y0b + H + 0.020,
      r'$M-T_0$ ordered', E_1)

y0c = YC_C - H / 2
ax.add_patch(Rectangle((XF0, y0c), XT0 - XF0, H, facecolor=C_OV,
                       edgecolor=E_OV, linewidth=0.75, zorder=3.5))
ax.text((XF0 + XT0) / 2.0, y0c + H / 2, r'$\Delta$', ha='center', va='center',
        fontsize=FS_OV, color=T_OV, zorder=4)

for xv, ytop in ((XF0, y0b - 0.02), (XT0, y0a - 0.02)):
    ax.plot([xv, xv], [y0c + H + 0.02, ytop], color=C_GUIDE,
            lw=.55, ls=(0, (2.4, 2.0)), zorder=1)

ax.text(XT0 + 0.45, YC_C + 0.115, 'needs an order, none available',
        ha='left', va='center', fontsize=8.4, color=E_OV)
ax.text(XT0 + 0.45, YC_C - 0.115, r'$\Delta = T_0 - C_0$',
        ha='left', va='center', fontsize=8.8, color=C_SUB)

lab_arts = []
for tag, name, ycen in (('(a)', 'Template', YC_A),
                        ('(b)', 'Calibrated', YC_B),
                        ('(c)', 'Over-zeroed', YC_C)):
    lab_arts.append(ax.text(-2.10, ycen, '%s  %s' % (tag, name),
                            ha='center', va='center',
                            fontsize=FS_LAB, color=C_TXT))

handles = [Patch(facecolor=C_0, edgecolor=E_0, lw=.5, label='zero'),
           Patch(facecolor=C_1, edgecolor=E_1, lw=.5, label='positive'),
           Patch(facecolor=C_OV, edgecolor=E_OV, lw=.5, label='over-zeroed')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
           fontsize=FS_LEG, handlelength=1.05, handleheight=0.85,
           columnspacing=1.7, handletextpad=0.45, bbox_to_anchor=(0.5, 0.016))

fig.canvas.draw()
_r = fig.canvas.get_renderer()
_w_lab = max(t.get_window_extent(_r).width for t in lab_arts) / fig.dpi   # in
_xs = 1.0 / W_CELL                                                        # units per in
_xl = -(LAB_GAP + _w_lab + LAB_PAD) * _xs
ax.set_xlim(_xl, X_RIGHT)
FIGW = (X_RIGHT - _xl) * W_CELL
fig.set_size_inches(FIGW, FIGH)
_xc = -(LAB_GAP + _w_lab / 2.0) * _xs
for _t in lab_arts:
    _t.set_x(_xc)

out = os.path.join(config.FIG_DIR, 'figure1_tied_ranks.png')
fig.savefig(out, dpi=DPI, facecolor='white')

print('saved', out, '%.2f x %.2f in' % (FIGW, FIGH))
print('schematic: M = %d, T0 = %d, F0 = %d, Delta = %d cells' % (XM, XT0, XF0, XT0 - XF0))
