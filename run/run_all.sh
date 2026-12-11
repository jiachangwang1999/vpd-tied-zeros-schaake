#!/usr/bin/env bash
# Run the whole chain. The forecast archive is needed from stage 3 on, and
# stage 3 is by far the longest: the fit visits every land point of the
# training period. Start it in the background and watch results/log_scc.txt.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

for stage in 01_prep 02_pool 03_calibrate 04_ensemble 05_diagnostics 06_figures; do
    echo
    echo "########## $stage ##########"
    bash "$HERE/$stage.sh"
done

echo
echo "done. intermediate products in $ROOT/work, figures in $ROOT/figures_out"
