#!/usr/bin/env bash
# The six figures, written to figures_out/.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run figures/figure1_tied_ranks.py
run figures/figure2_tie_breaking.py
run figures/figure3_field_enlargement.py
run figures/figure4_wet_frequency.py
run figures/figure5_member_fields.py
run figures/figure6_regional_crps.py
