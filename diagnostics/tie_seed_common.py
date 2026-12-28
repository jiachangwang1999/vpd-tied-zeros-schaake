# -*- coding: utf-8 -*-
"""Shared settings for the 2026-12-22 tie-breaking seed sensitivity experiment.

WorkBuddy 2026-12-22. Only reads formal inputs; writes only under
work/tie_seed_sensitivity/. The formal manuscript, tables and figures are untouched.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PKG))
import config
DEST = Path(config.WORK_DIR) / 'tie_seed_sensitivity'
DAYS_DIR = DEST / 'days'
DLL = DEST / 'tie_seed.dll'
WORK = Path(config.WORK_DIR)

VERSION = 'tie_seed_sensitivity_v1'
NDAY = 731
NMEM = 50
NLAND = 278827
NFIELD = NDAY * NMEM          # 36550 fields = days x members
SEED_ROOT = 20261222
ROUNDS = list(range(0, 11))   # 0 = baseline formal stream; 1..10 = independent replicates
METHODS = ['RND', 'NBR_shared', 'NBR_independent', 'VPD']
ARMS = {m: i for i, m in enumerate(METHODS)}
METRICS = ['iso_total_per_field', 'iso_dry_per_field', 'iso_wet_per_field', 'vs', 'block']

SETTINGS = dict(
    version=VERSION,
    date='2026-12-22',
    executor='WorkBuddy',
    template_version='window7_v1',
    template_table='work/template_dates_window7_v1.npz',
    kernel_revision='tie_seed.c rev2 2026-12-22: exact double key ties ordered by the jitter stream (U, or W inside S==0), matching the two-stage stable sort of shuf.c',
    template_entry='diagnostics/isolated_cells.py calibrated_day(t) + calibration/template_sampling.py templates(t)',
    n_days=NDAY, n_land=NLAND, n_members=NMEM, n_fields=NFIELD,
    baseline_stream='U0 = default_rng(12345+t).random((50,N)); W = draw(0,t,1)',
    repeat_streams='draw(k,t,stream) = default_rng(SeedSequence([20261222,k,t,stream])).random((50,N))',
    rounds=ROUNDS,
    arms={
        'RND': 'dry-template members ordered by U',
        'NBR_shared': 'dry-template members ordered by S + 1e-9*U (formal NBR); S = sum of 8 valid land neighbour template rainfall (double accumulator)',
        'NBR_independent': 'dry-template members ordered by 1e-9*W where S == 0, else S + 1e-9*U (main new method)',
        'VPD': 'dry-template members ordered by -V + 1e-9*U (formal VPD)',
    },
    wet_template_order='all arms: wet-template members T>0 ordered by T + 1e-9*U0 (formal positive order fixed across rounds)',
    rank_rules='wet-template members rank above dry-template members; top w ranked members receive the w positive sorted SCC values ascending',
    scoring='iso > 0 mm with no valid wet land neighbour (8-neighbour land mask); VS all adjacent land pairs incl. diagonal, one per pair, p=0.5; 1-deg fair CRPS 20x20 non-overlapping blocks, >=90% land, 635 blocks',
    references='work/per_field/table1.csv, table2.csv, work/daily.csv, work/local_vs/daily.csv, work/block_scores.npz',
    compiler='cc -O3 -march=native -shared diagnostics/tie_seed.c',
    out_dir='work/tie_seed_sensitivity',
)
HASH = hashlib.sha1(json.dumps(SETTINGS, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def draw(k, t, stream, shape=(NMEM, NLAND)):
    ss = np.random.SeedSequence([SEED_ROOT, int(k), int(t), int(stream)])
    return np.random.default_rng(ss).random(shape)


def write_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj), encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
