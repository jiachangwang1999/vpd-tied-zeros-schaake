# Tied Zeros in Precipitation Ensemble Reordering: Spatial Impacts and a Physically Informed Solution

This repository contains the analysis code for daily Australian forecasts in 2024–2025. It compares Random, Neighboring rainfall and vapor pressure deficit (VPD) within the Schaake Shuffle. The three orderings use the same 50 calibrated values and the same 50 template dates each day.

## Try the methods without meteorological data

Use Python 3.11 or newer, a C compiler with a GCC-compatible command line, and a fresh environment. The local tests used Python 3.13.5, NumPy 2.5.1, SciPy 1.18.0, Matplotlib 3.11.1, netCDF4 1.7.4 and pandas 3.0.3. Other combinations have not been tested. Set CC to a compiler executable if cc is unavailable. An absolute path to Zig is also supported. Windows users can set $env:CC in PowerShell.

```sh
python -m pip install -r requirements.txt
python run.py smoke
python run.py paper --plan
```

The smoke test compiles production/shuf.c and checks all three rankings against NumPy on a synthetic 3 × 3 grid, including positive rainfall ties, dry pair counts, preservation of calibrated values and isolated cells. It also tests the daily VPD calculation. Use a separate checkout for the full run because the smoke test creates a library under work/.

## Inputs for the paper run

Source data and provider download utilities are excluded. Obtain data via the [Australian Bureau of Meteorology](https://www.bom.gov.au/climate/maps/) and [ECMWF TIGGE archive](https://ecds.ecmwf.int/datasets/tigge-forecasts). The two NetCDFs are **prepared inputs**. Provider downloads must be assembled, matched by valid date and aligned to the same land-point order before this workflow starts. This package does not download the data, create the land mask or regrid native TIGGE files.

| Path under data/ | Required contents |
| --- | --- |
| awap_rainfall_1991_2025_v2.nc | rainfall in mm/day, float32, dimensions time × land_point (12,784 × 278,827), daily from 1991-01-01. Include time, lat_land, lon_land and the 691 × 886 land_mask. |
| ecmwf_rainfall_2016_2025.nc | ecmwf_tp in mm, float32 (3,593 × 278,827), daily from 2016-03-01. Include time, lat_land, lon_land. Use the 00 UTC unperturbed control, accumulated over 24 hours and mapped by nearest neighbor to the 0.05° AWAP grid. |
| awap_extra_np/ | Four NumPy arrays on the same land grid, the date vector and the previous-day boundary values described below. |

Supply tmax_19910101_20231231.npy, tmin_19910101_20231231.npy, vprp9am_19910101_20231231.npy and vprp3pm_19910101_20231231.npy. Each is a 12,053 × 278,827 float32 array in day and land-point order (°C and hPa). Supply dates_19910101_20231231.npy as a daily YYYYMMDD integer vector and 19901231.npz with the previous day's tmax, vprp9am and vprp3pm land vectors.

Both grids use days since 1991-01-01 and the same land mask in the same order. The mask is flattened in row-major order, with latitude increasing from south to north. The rainfall day ends at 09:00 local time. AWRA-L v7 weights combine the previous maximum temperature and current minimum (0.85/0.15), and the previous 09:00 and 15:00 pressures (0.2/0.8). See calibration/vpd_methods.py for the temperature guard and nonnegative deficit. The optional alignment check in prep/awap_extra.py --verify also expects the corresponding packed rainfall grids under data/awap_daily/.

### Optional conversion of local files

Skip this step when the arrays are ready. The paper run starts with prepared data. For users who already have packed grids, `python run.py inputs` converts local files under data/awap_extra/{tmax,tmin,vprp9am,vprp3pm}/ named YYYYMMDDYYYYMMDD.grid.Z into arrays. This optional step requires gzip, the temperatures and pressures for 1991–2023, and the previous day's values specified above. Use an empty VPD_EXTRA_DIR for conversion to avoid overwriting an existing set of arrays.

### Fitted SCC parameters

The repository includes the fitted SCC parameters used in the paper at [`reference/params.npz`](reference/params.npz). Both `python run.py paper` and `python run.py reference` use this file directly. You only need to supply the meteorological inputs described above.

The restore script checks the SHA-256 checksum of the parameter file, the solver identifier, the grid correspondence and the evaluation dates before extracting the test arrays from the two NetCDFs. The fit uses observations from 1991–2023 and paired forecasts and observations from 2018–2023. The paper uses the archived joint refit, including the fallback for fully censored grid-cell months.

A separate command, `python run.py calibrate`, estimates parameters using the Python implementation. Use a fresh directory for this alternative. Its optimizer can yield different estimates from the archived accelerated fit. Some verification tests and case plots check the published counts exactly and may reject a new fit. The optional refit does not recreate the historical sequence of incremental updates to the archived parameters.

## Full analysis

Run `python run.py paper` in a fresh checkout with all inputs ready. Use an empty writable work area with substantial free disk space and memory. The full analysis includes several passes over 731 days and the ten-repeat sensitivity experiment. Use an individual stage to resume after checking that all cached files belong to the same configuration. Avoid mixing stale outputs. Do not disable Python assertions.

| Stage, in order | Products or checks |
| --- | --- |
| templates | Build monthly storage pools and the 731 × 50 window7_v1 date table. Dates are drawn without replacement from a ±7 calendar-day window across 1991–2023. |
| reference | Load the bundled SCC parameters and prepare `obs_te.npy` and `fc_te.npy`. |
| kernel | Compile the production shuffle library. |
| replay | Reconstruct the three orderings and save national daily records and 1° block scores. |
| diagnostics | Compute pairings, variogram scores, the distribution of excess zeros, mapped scores, nine-scale fair CRPS and the Figure 3 maximum. |
| verify | Check calendar sampling, calibrated samples, three orderings, national summaries, both tables and multiscale scores. |
| figures | Render seven main figures and three supplementary figures. |
| sensitivity | Compile the seed experiment and evaluate the baseline plus ten randomized repeats. NBR_shared is the paper method. NBR_independent is an auxiliary control. |

The stages are available as `python run.py STAGE`. Set VPD_DATA_DIR to a different input folder. Set VPD_EXTRA_DIR to the location of the prepared arrays if they are outside data/awap_extra_np. Other overrides are VPD_POOL_DIR, VPD_CALIB_DIR, VPD_WORK_DIR, VPD_PROD_DIR and VPD_FIG_DIR. Use absolute paths. Several stages use multiple worker processes. Start with a small number of workers when resources are limited. The archive includes no compiled libraries or raw meteorological grids.

## Where to find the results

| Item | Source | Output under the default directories |
| --- | --- | --- |
| Figures 1 and 2 | figures/figure1_framework.py and figure2_tie_breaking.py | figures_out/methods/figure1_framework.png and figures_out/paper/fig_2.png |
| Figure 3 | figures/figure3_compare.py --binary | figures_out/figure3_binary.png |
| Figure 4 | diagnostics/delta_counts.py and figures/figure4_delta.py | figures_out/paper/fig_4.png |
| Figure 5 and S1–S3 | figures/extract_cases.py and figure5_cases.py, with figures/picks/pick_big_final.json | figures_out/paper/fig_5.png and fig_S1.png to fig_S3.png |
| Figure 6 | diagnostics/aggregate_maps.py, diagnostics/fig5_crps050.py and figures/figure6_spatial.py | figures_out/paper/fig_6.png |
| Figure 7 | diagnostics/fair_crps_scales.py and figures/figure7_crps.py | figures_out/paper/fig_7.png and rainfall_1deg.csv |
| Tables 1 and 2 | diagnostics/per_field_tables.py | work/per_field/table1.csv and table2.csv |
| Seed sensitivity | diagnostics/tie_seed_*.py and diagnostics/tie_seed.c | work/tie_seed_sensitivity/summary.csv |

For Figure 4 the denominator is the number of isolated wet cells paired with dry templates under Random. Figures 5 and S1–S3 use fixed zero-based member indices and 200 × 200 windows. The cases were selected for illustration, favoring the regional ordering Random > Neighboring rainfall > VPD. Each window maximizes the Random count for that member. Isolated cells are identified on the full grid before clipping. Figure 6 uses 0.5° blocks, Table 2 and Figure 7b use 1° blocks, and Figure 7a covers nine scales from 0.05° to 3°. Table 1 aggregates counts across 36,550 fields before calculating rates. Internal labels RND, NBR (also trc) and VPD denote the three methods.

## Validation scope

The synthetic test, reconstruction of the evaluation arrays from aligned grids, regeneration of the template-date table, selected national replay days, first-day seed experiment, three verification scripts, both tables and all ten plots were checked with the study inputs or saved intermediate products. The entire pipeline from raw packed inputs and the optional Python refit have not been rerun end to end in this distribution.

The MIT license covers the software. Obtain the source data separately under the providers' terms.
