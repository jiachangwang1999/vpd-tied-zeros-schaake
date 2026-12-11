# Code for "Tied Zeros in the Schaake Shuffle: Consequences and Tie-Breaking by Vapor Pressure Deficit"

Code for the paper. It covers the chain behind the figures, the two tables and
the numbers quoted in the text: converting the packed Bureau grids to arrays
on the land grid, building the monthly template pools from the observed
record, calibrating the forecast, ordering the tied zeros in three ways, and
scoring what each ordering produces.

Neither the observations nor the forecasts are redistributed. The rainfall
analyses are published by the Australian Bureau of Meteorology and the
forecasts by ECMWF; both are public and both are downloaded from the sources
listed below.

---

## 1. Layout

```
config.py        every path the package reads and writes
prep/            the packed AWAP grids, converted to arrays on the land grid
calibration/     template pools, the seasonal calibration, the calibrated members
diagnostics/     the orderings, the counts, the scores and the checks
figures/         the six figures
  picks/         the cells and days that Figure 5 shows
run/             shell drivers that call the above in order
data/            input, not included
pool/ results/ work/ figures_out/    written at run time
```

Every script can be run on its own. They import each other by plain module
name, so `config.py` adds the four directories to the import path on import;
nothing depends on the working directory.

## 2. Requirements

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

`netCDF4` needs the netCDF C library, which the wheels for Linux, macOS and
Windows already carry. The calibration, the orderings and the scores all run
on the CPU and use the cores that are available.

## 3. Data sources

| Input | Source | Where the code expects it |
| --- | --- | --- |
| Daily rainfall analyses, 0.05 degree | Australian Bureau of Meteorology, AWAP | `data/awap_rainfall_1991_2025_v2.nc` |
| 24-hour rainfall forecast, control member | ECMWF, TIGGE archive | `data/ecmwf_rainfall_2016_2025.nc` |
| 50-member rainfall forecast, test period | ECMWF, TIGGE archive | `data/ecmwf_ens_test_50mem.nc`, exploratory branch only |

The vapor pressure deficit of a template day is not a field in any of these
files. It is computed from the daily maximum and minimum temperature and the
9 am vapor pressure, which the Bureau publishes on the same grid as the
rainfall. Those three variables arrive as packed text grids and are converted
to arrays on the 278,827-point land grid by `prep/awap_extra.py`, the first
stage of the chain; `build_template_pool.py` then reads them from
`data/awap_extra_np/`. The conversion is the one place where the grid is
flipped, since the Bureau writes north to south and the land mask runs the
other way, which is why `awap_extra.py --verify` compares a rainfall day
against the analysis file point by point before the rest is trusted.

`data/fc_vpd/fc_vpd_rank.npy` and `data/_prep/nn_index_cache.npz` are two
further inputs that the chain does not produce. Both belong to the exploratory
branch and neither is read anywhere on the path the paper takes.

The analysis and forecast files share one land mask and one 0.05 degree grid;
`config.py` holds the paths, and `VPD_DATA_DIR` moves them all at once.

The three windows, fixed throughout:

| Stage | Window |
| --- | --- |
| Template period | 1991-01-01 to 2023-12-31 |
| Training period | 2018-01-01 to 2023-12-31 |
| Test period | 2024-01-01 to 2025-12-31 |

The windows follow one day index counted from 1991-01-01, the first day of the
analysis record. `TR0` is 9862, the first day of 2018; `TR1` and `TE0` are both
12053, the first day of 2024, so the upper end is exclusive. `SCC_TR0` and
`SCC_TR1` override the first two from the environment.

## 4. Running the chain

```bash
export VPD_DATA_DIR=$PWD/data

bash run/01_prep.sh         # temperature and vapor pressure on the land grid
bash run/02_pool.sh         # monthly template pools
bash run/03_calibrate.sh    # fit, then generate and score the members
bash run/04_ensemble.sh     # the three orderings of one common ensemble
bash run/05_diagnostics.sh  # counts, scores, tables
bash run/06_figures.sh      # figures 1-6 and table 1
```

`run/run_all.sh` calls the six in order. Each stage writes into
`pool/`, `results/`, `work/` and `figures_out/`, all created on import of
`config.py`; nothing is written next to the scripts.

Stage 3 is by far the longest. The fit visits every land point of the
training period, and `log_scc.txt` in `results/` records each block as it
finishes. Stage 5 visits all 731 test days once per ordering and takes a few
hours on eight cores.

## 5. Figures and tables

| Item | Produced by | Reads |
| --- | --- | --- |
| Figure 1, the tied ranks at one cell | `figures/figure1_tied_ranks.py` | - |
| Figure 2, the same cell under three orderings | `figures/figure2_tie_breaking.py` | - |
| Figure 3, two kinds of anomalous position | `figures/figure3_field_enlargement.py` | `results/`, `pool/` |
| Figure 4, wet frequency against the VPD percentile | `figures/figure4_wet_frequency.py` | `work/vpd_wet_frequency.json`, `work/vpd_dry_neighbors.json` |
| Figure 5, one member on four days | `figures/figure5_member_fields.py` | `results/`, `pool/`, `figures/picks/` |
| Figure 6, regional score against rainfall class | `figures/figure6_regional_crps.py` | `work/block_scores.npz` |
| Table 1, over-zeroed against isolated | `diagnostics/table1_contingency.py` | `results/`, `pool/` |
| Table 2, isolated cells by type | `diagnostics/table2_isolated_by_type.py` | `results/`, `pool/` |

Figures 1 and 2 are schematic: they draw one cell of one day and carry no
data beyond that cell, so they need nothing from the runs. Figures 3 and 5
draw from the calibrated ensemble and the template pool, so they follow
stage 3. Figures 4 and 6 and the two tables read what stage 5 writes.

## 6. Configuration

All nine paths live in `config.py` and can be overridden by the environment
variable of the same name:

| Variable | Default | Holds |
| --- | --- | --- |
| `VPD_DATA_DIR` | `./data` | the input files |
| `VPD_OBS_FILE` | `./data/awap_rainfall_1991_2025_v2.nc` | the rainfall analyses |
| `VPD_AWAP_RAW` | `./data/awap_extra` | the packed temperature and vapor pressure grids |
| `VPD_AWAP_RAIN_RAW` | `./data/awap_daily` | the packed rainfall grids, read by `--verify` only |
| `VPD_EXTRA_DIR` | `./data/awap_extra_np` | the converted arrays |
| `VPD_POOL_DIR` | `./pool` | the monthly template pools |
| `VPD_CALIB_DIR` | `./results` | the fitted parameters, the members, and `pool/` inside it |
| `VPD_WORK_DIR` | `./work` | everything the diagnostics write |
| `VPD_FIG_DIR` | `./figures_out` | the figures |

The runs themselves are configured by constants at the top of each script,
which the environment may override: `SCC_MODE` (the calibration is fitted on
the whole grid by default, or on a box for a quick look), `SCC_TR0`/`SCC_TR1`
(the training window), `NDAY` (the test period), `SCC_PROCS` (processes) and
`SCC_SKIP_EVAL` (stop after the parameters).

The diagnostics visit the whole test period by default. `NDAY` and `STEP`
shorten that for a first look: `NDAY=10 STEP=73` gives ten days spread over
the 731 and finishes in minutes, at which point the counts are indicative
rather than the numbers in the paper.

## 7. Notes

- The calibrated members are drawn cell by cell, so the distribution is right
  at every cell and nothing ties one cell to its neighbor. Ordering the tied
  zeros is the step that supplies the dependence in space and in time; the
  paper reports what changes when the zeros are ordered by the vapor pressure
  deficit instead of at random.
- Four orderings carry the paper: `scc` for the calibrated marginal before any
  ordering, and `rnd`, `trc`, `vpd` for the three ways of placing the members.
  `daily_metrics.py` also holds `ecc_*` and `trc5` from an earlier comparison
  against an ordering taken from the raw ensemble; they are kept for
  completeness and none of them contributes a number to the paper.
- The seeds differ by purpose rather than by accident. Members are drawn with
  `1234 + t`; the second stream that places the VPD ordering is `1234 + t +
  777`; the random key of the `rnd` ordering is `12345 + t`. Every script that
  needs one of these rebuilds it from the same expression, which is why the
  orderings agree from script to script.
- `results/pool/` holds the monthly template pools of the observed record, one
  file per month, written by `evaluate_calibration.py` beside the parameters.
  `order_members.py` reads them next to the pools in `pool/`.
- `SCC_SKIP_EVAL=1` fits and stops, which is what to use when only the
  parameters are of interest.
- `audit.py` recomputes the counts and the block scores by a second,
  deliberately different route and compares them position by position. It is
  the script to run first if a number in the paper has to be reproduced.
