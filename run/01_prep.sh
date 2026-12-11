#!/usr/bin/env bash
# Temperature and vapor pressure on the land grid, which is what the deficit
# of a template day is computed from. The rainfall analyses are the only other
# input at this stage.
#
# The packed grids must already be under data/awap_extra (tmax, tmin, vprp9am)
# and data/awap_daily. Converting the full record takes a few hours over eight
# processes; --verify alone takes seconds and is the check to run first.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run prep/awap_extra.py

