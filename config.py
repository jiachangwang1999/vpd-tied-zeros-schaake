# -*- coding: utf-8 -*-
"""Paths and import roots for the package.

The code sits in five directories whose modules import each other by plain
module name, so the directories are added to the import path here, once. That
is what lets every script be run on its own from any working directory.

Each path can be overridden by an environment variable of the same name.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

for _sub in ('prep', 'calibration', 'diagnostics', 'figures', 'production'):
    _p = os.path.join(HERE, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Input. The AWAP daily rainfall analyses are the record behind both the
# climatology and the templates; the archived TIGGE control forecast supplies
# the test-period predictors.
DATA_DIR = os.environ.get('VPD_DATA_DIR') or os.path.join(HERE, 'data')
OBS_FILE = os.environ.get('VPD_OBS_FILE') or os.path.join(
    DATA_DIR, 'awap_rainfall_1991_2025_v2.nc')

# The packed grids that predate the package: temperature and vapor pressure
# under AWAP_RAW_DIR, rainfall under AWAP_RAIN_RAW. Only the alignment check in
# awap_extra.py reads the rainfall grids.
AWAP_RAW_DIR = os.environ.get('VPD_AWAP_RAW') or os.path.join(DATA_DIR, 'awap_extra')
AWAP_RAIN_RAW = os.environ.get('VPD_AWAP_RAIN_RAW') or os.path.join(DATA_DIR, 'awap_daily')

# The arrays on the land grid, written by prep/awap_extra.py and read by
# calibration/build_template_pool.py.
EXTRA_DIR = os.environ.get('VPD_EXTRA_DIR') or os.path.join(DATA_DIR, 'awap_extra_np')

# The monthly template pool of the observed record (pool_KK.npy, vpdp_KK.npy,
# pdat_KK.npy), written by build_template_pool.py and read by
# template_sampling.py and the orderings.
POOL_DIR = os.environ.get('VPD_POOL_DIR') or os.path.join(HERE, 'pool')
TEMPLATE_DIR = POOL_DIR

# Written by seasonal_calibration.py: the fitted parameters, the calibrated
# members of the test period, and results/pool.
CALIB_DIR = os.environ.get('VPD_CALIB_DIR') or os.path.join(HERE, 'results')

# Everything the diagnostics write and the figures read.
WORK_DIR = os.environ.get('VPD_WORK_DIR') or os.path.join(HERE, 'work')

# The daily replay (production/final_replay.py) writes its per-day records and
# paper_blocks/ here.
PROD_DIR = os.environ.get('VPD_PROD_DIR') or os.path.join(WORK_DIR, 'production')

# The compiled shuffle library built from production/shuf.c.
SHUF_DLL = os.environ.get('VPD_SHUF_DLL') or os.path.join(WORK_DIR, 'shuf.dll')

# The manuscript and supplementary figures.
FIG_DIR = os.environ.get('VPD_FIG_DIR') or os.path.join(HERE, 'figures_out')

for _d in (POOL_DIR, CALIB_DIR, WORK_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)
