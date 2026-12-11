# -*- coding: utf-8 -*-
"""
Figure 2. The three ways of breaking the tied ranks.

Five rows on a single cell: the template, its run of zeros ordered by the
surrounding rainfall, by the vapor pressure deficit and at random, and the
calibrated marginal that receives the ranks. The dashed frame marks the
over-zeroed segment, the part no template can order.

Usage: python figure2_tie_breaking.py
"""
import os
import sys
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

C_0 = '#E8A33D'; E_0 = '#B0741E'
C_1 = '#7BA5D4'; E_1 = '#3B6795'
C_OV = '#8FCC9C'; E_OV = '#4A8055'
C_TXT = '#111111'; C_SUB = '#4E4E4E'

FS_LAB, FS_CELL, FS_LEG = 9.8, 7.8, 9.2
FS_ELL = 13.5

H = 0.42
PITCH = 0.86
YC = [3.84, 2.98, 2.12, 1.26, 0.40]
Y_TOP, Y_BOT = 4.30, -0.72

XT0, XF0 = 10, 5              # Δ = 5
NPO = 2
XM = XT0 + NPO + 1            # 13
X_RIGHT = 13.30

W_CELL = 0.450
LAB_GAP = 0.18
LAB_PAD = 0.10
FIGH = 4.06

fig = plt.figure(figsize=(7.30, FIGH), dpi=300)
ax = fig.add_axes([0.0, 0.045, 1.0, 0.930])
ax.set_xlim(-3.20, X_RIGHT)
ax.set_ylim(Y_BOT, Y_TOP)
ax.axis('off')

def cell(x, y0, fc, ec, txt=None, tc=C_TXT, fs=FS_CELL, w=1.0, bold=False):
    ax.add_patch(Rectangle((x, y0), w, H, facecolor=fc, edgecolor=ec,
                           linewidth=0.34, zorder=3))
    if txt:
        ax.text(x + w / 2, y0 + H / 2, txt, ha='center', va='center',
                fontsize=fs, color=tc, zorder=4,
                fontweight='bold' if bold else 'normal')

def ell(x, y0, fc, ec, tc):
    cell(x, y0, fc, ec, txt='\u22ef', tc=tc, fs=FS_ELL, bold=True)

def ramp(c0, c1, n):
    a, b = mc.to_rgb(c0), mc.to_rgb(c1)
    return [mc.to_hex([a[k] + (b[k] - a[k]) * i / (n - 1) for k in range(3)])
            for i in range(n)]

def label_style(c):
    r, g, b = mc.to_rgb(c)
    if 0.299 * r + 0.587 * g + 0.114 * b < 0.40:
        return 'white'
    return '#111111'

COLS_NB = ramp('#EFD2CB', '#7E3323', XT0)    # neighboring rainfall, low to high
COLS_VPD = ramp('#5B2D82', '#D4C0E8', XT0)   # vapor pressure deficit, high to low
COLS_RND = ['#C9C9C9'] * XT0

LABELS = [r'$1$', r'$2$', None,
          r'$C_0\!-\!1$', r'$C_0$', r'$C_0\!+\!1$', r'$C_0\!+\!2$',
          None, r'$C_0\!+\!4$', r'$T_0$']

def pos_tail(y0):
    for k in range(NPO):
        cell(XT0 + k, y0, C_1, 'white')
    ell(XT0 + NPO, y0, C_1, 'white', label_style(C_1))

# ================= (1) Template =================
y0 = YC[0] - H / 2
for i in range(XT0):
    if i in (2, 7):
        ell(i, y0, C_0, 'white', label_style(C_0))
    else:
        cell(i, y0, C_0, 'white')
pos_tail(y0)

# ================= (2)-(4) =================
for ycen, cols in ((YC[1], COLS_NB), (YC[2], COLS_VPD), (YC[3], COLS_RND)):
    y0 = ycen - H / 2
    for i in range(XT0):
        if LABELS[i] is None:
            ell(i, y0, cols[i], 'white', label_style(cols[i]))
        else:
            cell(i, y0, cols[i], 'white', txt=LABELS[i],
                 tc=label_style(cols[i]))
    pos_tail(y0)

# ================= (5) Calibrated =================
y0 = YC[4] - H / 2
for i in range(XF0):
    if i == 2:
        ell(i, y0, C_0, 'white', label_style(C_0))
    else:
        cell(i, y0, C_0, 'white')
for k in range(XT0 - XF0):
    if k == 2:
        ell(XF0 + k, y0, C_OV, E_OV, label_style(C_OV))
    else:
        cell(XF0 + k, y0, C_OV, E_OV)
pos_tail(y0)

lab_arts = []
for k, (name, ycen) in enumerate((('Template', YC[0]),
                                 ('Surrounding rainfall', YC[1]),
                                 ('VPD', YC[2]),
                                 ('Random', YC[3]),
                                 ('Calibrated', YC[4]))):
    dy = 0.15 if k in (1, 2) else 0.0
    lab_arts.append(ax.text(-1.80, ycen + dy, name, ha='center', va='center',
                            fontsize=FS_LAB, color=C_TXT))
for txt, ycen in (('(small $\\rightarrow$ large)', YC[1]),
                  ('(large $\\rightarrow$ small)', YC[2])):
    lab_arts.append(ax.text(-1.80, ycen - 0.15, txt, ha='center', va='center',
                            fontsize=FS_LAB, color=C_TXT))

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

top = YC[1] + H / 2 + 0.10
bot = YC[4] - H / 2 - 0.10
E = 0.03
ax.add_patch(Rectangle((XF0 - E, bot), XT0 - XF0 + 2 * E, top - bot,
                       facecolor='none', edgecolor='#111111', lw=0.95,
                       linestyle=(0, (2.6, 2.0)), zorder=6,
                       path_effects=[pe.withStroke(linewidth=1.5,
                                                   foreground='white')]))

yleg = -0.44
BW0, BW1 = 0.40, 0.62
GAP_IN, GAP_BTW = 0.12, 0.55
CHW = 0.155

items = [('zero', 'solid', C_0, E_0),
         ('positive', 'solid', C_1, E_1),
         ('over-zeroed', 'solid', C_OV, E_OV),
         ('Surrounding rainfall', 'grad', ramp('#EFD2CB', '#7E3323', 9), C_SUB),
         ('VPD', 'grad', ramp('#D4C0E8', '#5B2D82', 9), C_SUB),
         ('Random', 'grad', ['#C9C9C9'] * 9, C_SUB)]

widths = [(BW0 if k == 'solid' else BW1) + GAP_IN + len(n) * CHW
          for n, k, _, _ in items]
total = sum(widths) + GAP_BTW * (len(items) - 1)
x = _xl + ((X_RIGHT - _xl) - total) / 2

for (name, kind, col, ec), w in zip(items, widths):
    bw = BW0 if kind == 'solid' else BW1
    if kind == 'solid':
        ax.add_patch(Rectangle((x, yleg - 0.105), bw, 0.21, facecolor=col,
                               edgecolor=ec, lw=0.5, zorder=3))
    else:
        seg = bw / len(col)
        for k, c in enumerate(col):
            ax.add_patch(Rectangle((x + k * seg, yleg - 0.105), seg * 1.02,
                                   0.21, facecolor=c, edgecolor='none',
                                   zorder=3))
        ax.add_patch(Rectangle((x, yleg - 0.105), bw, 0.21, facecolor='none',
                               edgecolor=C_SUB, lw=0.45, zorder=4))
    ax.text(x + bw + GAP_IN, yleg, name, ha='left', va='center',
            fontsize=FS_LEG, color=C_TXT)
    x += w + GAP_BTW

out = os.path.join(config.FIG_DIR, 'figure2_tie_breaking.png')
fig.savefig(out, dpi=300, facecolor='white')

print('saved', out, '%.2f x %.2f in' % (FIGW, FIGH))
print('bar %.3f in, gap %.3f in' % (H / 1.331, (PITCH - H) / 1.331))
