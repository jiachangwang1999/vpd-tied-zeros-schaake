# -*- coding: utf-8 -*-
"""Independent NumPy/SciPy check of the RND maximum found by find_peak41.py.

Recomputes the member counts of the peak field, confirms that it is the
Figure 3 field (day 639, 2025-10-01, member 24), and redraws the three panels
raw forecast, observation and the RND field.
"""
from common import *
from scipy.ndimage import convolve
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

EXPECTED_TOTAL = 68772958  # window7_v1 RND isolated total over 731 x 50

df = pd.read_csv(folder / 'rnd_isolated_by_member.csv').set_index('date').sort_index()
tt = df.pop('day_index')
assert df.shape == (731, 50) and len(set(tt)) == 731 and df.values.sum() == EXPECTED_TOTAL
print(df.stack().nlargest(5))
peak = df.values.max()
print('ties', np.sum(df.values == peak))


def isolated(x):
    w = ia.to_grid(x) > 0
    return w & (convolve(w.astype('u1'), np.ones((3, 3)), mode='constant') == 1)


for i, j in zip(*np.where(df.values == peak)):
    t = int(tt.iloc[i]); m = int(df.columns[j])
    k, o, f, y = ia.calibrated_day(t)
    T, _ = TS.templates(t)
    rnd = np.random.default_rng(12345 + t).random(T.shape)
    order = sa.order_key(T, rnd, rnd)
    A = np.empty_like(T)
    np.put_along_axis(A, order, np.sort(y.astype('f4'), axis=0), axis=0)
    counts = np.array([isolated(v).sum() for v in A])
    assert np.array_equal(counts, df.iloc[i].values)
    iso_m = isolated(A[m])
    paired = (ia.to_grid(T[m]) == 0) & iso_m
    print('date day member obs raw rnd dry', df.index[i], t, m,
          isolated(o).sum(), isolated(f).sum(), iso_m.sum(), paired.sum())
    dest = Path(config.WORK_DIR) / 'case41'
    assert (t, m, iso_m.sum(), paired.sum()) == (639, 24, 4606, 4369)
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': '#15384c', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2))
    fig.subplots_adjust(left=.018, right=.982, bottom=.11, top=.76, wspace=.045)
    fig.text(.02, .92, f'{df.index[i]}    /    RND single member with the most isolated wet cells',
             fontsize=16, weight='bold')
    colors = ['#f8f2e4', '#c9e3f6', '#a7d1ef', '#84bce6', '#60a4d7', '#408bc5', '#2472b2', '#125a99', '#0a447c', '#062f5c', '#031c3c']
    labs = ['0', '<0.1', '0.1-0.5', '0.5-1', '1-2', '2-5', '5-10', '10-25', '25-50', '50-100', '>=100 mm']
    cm = ListedColormap(colors); cm.set_bad('#e2e8eb')
    norm = BoundaryNorm([-1, 1.e-45, .1, .5, 1, 2, 5, 10, 25, 50, 100, 1e6], len(colors))
    for ax, x, title in zip(axes, [f, o, A[m]],
                            ['Raw control forecast', 'Observations', f'SCC + RND   member index {m}']):
        ax.imshow(ia.to_grid(x), origin='lower', interpolation='none', cmap=cm, norm=norm)
        yy, xx = np.where(isolated(x))
        ax.axis('off'); ax.set_title(title, loc='left', weight='bold', fontsize=11)
        ax.set_title(f'{xx.size:,} isolated wet cells', loc='right', fontsize=10)
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in zip(colors, labs)],
               loc='lower center', ncol=len(labs), frameon=False, fontsize=10)
    fig.savefig(dest / 'peak_rnd_blue.png', dpi=320)
    fig.savefig(dest / 'peak_rnd_blue_preview.png', dpi=84)
