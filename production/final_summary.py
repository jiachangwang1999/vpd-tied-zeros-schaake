# -*- coding: utf-8 -*-
"""Summarise the daily replay records.

Reads work/production/DDD.json, checks the records, and writes daily.csv,
summary.csv and monthly.csv to work/.
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1]
if str(base) not in sys.path:
    sys.path.insert(0, str(base))
import config

run = Path(os.environ.get('VPD_PROD_DIR') or config.PROD_DIR)
work = Path(config.WORK_DIR)


def read(folder, t):
    return json.loads((folder / f'{t:03}.json').read_text())


df = pd.DataFrame([r for t in range(731) for r in read(run, t)])
assert (run / 'validation.txt').read_text().strip().endswith('passed')
assert len(df) == 2193 and np.isfinite(df.select_dtypes('number')).all().all()
assert df.groupby('date').wet.nunique().max() == 1
assert df.date.nunique() == 731 and df.maxRain.max() <= 1000
df.to_csv(work / 'daily.csv', index=False)
df.to_csv(run / 'daily.csv', index=False)

g = df.groupby('method', sort=False).agg(iso=('iso', 'sum'), block=('block', 'mean'), point=('point', 'mean'))
g['per_field'] = g.iso / (731 * 50)
for key in ['iso', 'block']:
    x = df.pivot(index='date', columns='method', values=key)
    g[key + '_reduction_pct'] = 100 * (1 - g[key] / g.loc['RND', key])
    for label, period in [('days', x), ('months', x.groupby(x.index.str[:7]).mean())]:
        for ref in ['RND', 'NBR']:
            g[key + '_' + label + '_better_than_' + ref] = period.lt(period[ref], axis=0).sum()
g.to_csv(work / 'summary.csv')
print(g.T)
df.assign(month=df.date.str[:7]).groupby(['month', 'method'])[['iso', 'block', 'point']].mean().to_csv(work / 'monthly.csv')
