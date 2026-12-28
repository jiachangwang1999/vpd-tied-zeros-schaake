"""2026-12-21 (window7_v1). Verify paper inputs, template table and calibrated fields.

The template sampling rule is the seasonal +/-7-day window implemented in
calibration/template_sampling.py; the saved table
work/template_dates_window7_v1.npz is checked against an independent
regeneration and against the production daily.csv.  Run with VPD_WORK_DIR /
VPD_PROD_DIR pointing at the staging tree before synchronising.
"""
import sys, csv, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config, isolated_cells as ia, template_sampling as TS
G = ia.GX
assert G.F.RAIN_CAP_MM == 1000 and G.NMEM == 50
z = np.load(Path(config.CALIB_DIR) / 'params.npz')
assert z['fallback'].sum() == 31045 and z['par'].shape == (278827, 5)
for k in range(1, 13):
    assert all((Path(G.POOL) / f'{s}_{k:02}.npy').is_file() for s in ('pool', 'vpdp'))

# --- template sampling table (window7_v1) -----------------------------------
tab = TS.load_table()
meta = tab['meta']
assert meta['version'] == 'window7_v1' and meta['seed'] == 1234
assert meta['seed_offset'] == 777 and meta['jitter_seed'] == 12345
assert meta['half_window'] == 7 and meta['nmem'] == 50 and meta['nday'] == 731
assert meta['eval_start'] == '2024-01-01' and meta['eval_end'] == '2025-12-31'
assert meta['hist_start'] == '1991-01-01' and meta['hist_end'] == '2023-12-31'
assert tab['dates'].shape == (731, 50) and tab['rows'].shape == (731, 50)
cal = TS._calendar()
for t in range(731):
    cand = TS.candidate_rows(t, cal)
    assert tab['n_candidates'][t] == cand.size
    assert cand.size == (470 if (2, 29) in TS.window_md(t) else 495)
    rng = np.random.default_rng(1234 + t + 777)
    pick = rng.choice(cand.size, size=50, replace=False)
    assert np.array_equal(tab['rows'][t], cand[pick]), t
    assert np.array_equal(tab['dates'][t], cal['dates'][cand[pick]]), t
    assert len(set(tab['dates'][t].tolist())) == 50, t
    # every drawn date lies in d-7..d+7 month-days and in 1991..2023
    md = TS.window_md(t)
    for x in tab['dates'][t]:
        assert (int(x) // 100 % 100, int(x) % 100) in md
        assert 19910101 <= int(x) <= 20231231
print('template table ok:', meta['version'], 'n_candidates unique',
      np.unique(tab['n_candidates'], return_counts=True))

# --- production daily / work daily ------------------------------------------
prod = Path(config.PROD_DIR)
for name, path in (('work', Path(config.WORK_DIR) / 'daily.csv'),
                   ('prod', prod / 'daily.csv')):
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 731 * 3, (name, len(rows))
wrows = list(csv.DictReader((Path(config.WORK_DIR) / 'daily.csv').open()))
prows = list(csv.DictReader((prod / 'daily.csv').open()))
assert len(wrows) == len(prows)
for a, b in zip(wrows, prows):
    assert (a['date'], a['method'], a['iso'], a['wet']) == (b['date'], b['method'], b['iso'], b['wet'])

# --- one calibrated field per test day --------------------------------------
for t in (153, 168, 453, 639):
    y = ia.calibrated_day(t)[3]
    assert np.isfinite(y).all() and y.max() <= 1000
    assert np.float32(y.max()) == float(prows[t * 3]['maxRain'])
    assert (y > 0).sum() == int(prows[t * 3]['wet'])
    if t == 153:
        assert y[22, 244548] == 0
    print(t, y.max(), (y > 0).sum())
assert Path(TS.TABLE_PATH).is_file()
print('Verified', config.CALIB_DIR, G.POOL, 'prod', prod)
