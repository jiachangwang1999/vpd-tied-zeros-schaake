#!/usr/bin/env bash
# Fit the calibration on the training period, then draw and score the members
# of the test period. One script does both: it calls evaluate_calibration when
# the fit is finished. Set SCC_SKIP_EVAL=1 to stop after the parameters.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run calibration/seasonal_calibration.py
