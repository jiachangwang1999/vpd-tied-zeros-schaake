#!/usr/bin/env bash
# Monthly template pools from the AWAP record. One pair of files per month:
# the rainfall field and the vapor pressure deficit of the same days.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run calibration/build_template_pool.py
