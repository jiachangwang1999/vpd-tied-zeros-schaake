"""Run the paper workflow in a fresh checkout, with prepared input grids."""
from pathlib import Path
import sys
import argparse
import os
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
STAGES = {
    'inputs': ['prep/awap_extra.py'],
    'templates': ['calibration/build_template_pool.py', 'calibration/template_sampling.py'],
    'calibrate': ['calibration/seasonal_calibration.py'],
    'reference': ['calibration/restore_reference.py'],
    'kernel': ['@main'],
    'replay': ['production/final_replay.py', 'production/final_verify.py',
               'production/paper_blocks.py', 'production/final_summary.py'],
    'diagnostics': [
        'diagnostics/import_final_blocks.py', 'diagnostics/local_vs.py',
        'diagnostics/summarize_vs.py', 'diagnostics/check_vs.py',
        'diagnostics/per_field_tables.py', 'diagnostics/delta_counts.py',
        'diagnostics/spatial42.py', 'diagnostics/spatial_native.py',
        'diagnostics/aggregate_maps.py', 'diagnostics/fair_crps_scales.py',
        'diagnostics/fig5_crps050.py', 'production/find_peak41.py', 'production/verify_peak41.py'],
    'verify': ['diagnostics/verify_final.py', 'diagnostics/verify_sampling.py',
               'diagnostics/verify_fair_crps_scales.py'],
    'figures': ['figures/figure1_framework.py', 'figures/figure2_tie_breaking.py',
                'figures/figure3_compare.py --binary', 'figures/figure4_delta.py',
                'figures/extract_cases.py',
                *[f'figures/figure5_cases.py {q}' for q in (100,75,50,25)],
                'figures/figure6_spatial.py', 'figures/figure7_crps.py'],
    'sensitivity': ['@seed', 'diagnostics/tie_seed_run.py',
                    'diagnostics/tie_seed_summarize.py', 'diagnostics/tie_seed_verify.py'],
    'smoke': ['@main', 'tests/smoke.py'],
}

def command(entry):
    if not entry.startswith('@'):
        return [sys.executable, '-B', *entry.split()]
    seed = entry == '@seed'
    work = Path(os.environ.get('VPD_WORK_DIR') or ROOT/'work')
    lib = work/'tie_seed_sensitivity/tie_seed.dll' if seed else Path(
        os.environ.get('VPD_SHUF_DLL') or work/'shuf.dll')
    source = 'diagnostics/tie_seed.c' if seed else 'production/shuf.c'
    compiler = os.environ.get('CC') or 'cc'
    args = [compiler] if Path(compiler).is_file() else shlex.split(compiler)
    if Path(args[0]).stem.lower() == 'zig' and len(args)==1:
        args.append('cc')
    return [*args, '-O3', '-shared', '-fPIC', source, '-o', str(lib)]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['paper', *STAGES])
    ap.add_argument('--plan', action='store_true', help='List commands without running them')
    a = ap.parse_args()
    os.chdir(ROOT)
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        ap.error('The verification scripts need Python assertions enabled.')
    os.environ.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[var]='1'
    for var,value in {'VPD_METHOD':'awra','SCC_MODE':'full','SCC_RAIN_CAP_MM':'1000',
                      'SCC_NDAY':'731','SCC_NMEM':'50','SCC_TR0':'9862'}.items():
        os.environ[var]=value
    for var in ('SCC_SELFTEST','SCC_SMOKE','FAIR_CRPS_DAYS'):
        os.environ.pop(var,None)
    stages = [k for k in STAGES if k not in ('smoke','calibrate','inputs')] if a.stage=='paper' else [a.stage]
    if a.stage=='paper' and not a.plan:
        import config
        required = [ROOT/'reference/params.npz', Path(config.OBS_FILE),
                    Path(config.DATA_DIR)/'ecmwf_rainfall_2016_2025.nc']
        extra = Path(config.EXTRA_DIR)
        vp15 = Path(os.environ.get('VPD_15_DIR') or extra)
        required.extend(extra / (var + '_19910101_20231231.npy')
                        for var in ('tmax','tmin','vprp9am','dates'))
        required.extend([vp15/'vprp3pm_19910101_20231231.npy',vp15/'19901231.npz'])
        for path in required:
            if not path.is_file():
                ap.error('Missing input: '+str(path))
        for path in (config.CALIB_DIR,config.POOL_DIR,config.WORK_DIR,config.PROD_DIR,config.FIG_DIR):
            if Path(path).exists() and any(p.name != 'blocks' or not p.is_dir() or any(p.iterdir()) for p in Path(path).iterdir()):
                ap.error('Use empty output directories for a fresh run. For a restart, select an individual stage. Occupied: '+str(path))
    for stage in stages:
        for entry in STAGES[stage]:
            args = command(entry)
            print(stage, ' '.join(map(str,args)), flush=True)
            if a.plan:
                continue
            if entry.startswith('@'):
                Path(args[-1]).parent.mkdir(exist_ok=True,parents=True)
            subprocess.run(args,check=True)
if __name__=='__main__':
    main()
