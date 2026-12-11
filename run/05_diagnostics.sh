#!/usr/bin/env bash
# The scores the figures and the two tables are built from.
#
# daily_metrics.py is deliberately not called here. It is kept as the
# exploratory branch that orders the members against the raw ensemble, and it
# needs three inputs the rest of the package does not use (the 50-member
# ensemble file, the forecast VPD ranks and the neighbor index). Its arms sit
# outside the four the paper reports. block_crps and audit still import it for
# the neighbor sum and the fair score, which need none of those files.
#
# The two scripts behind Figure 4 need only the template pool, so they would
# also run on their own after 02_pool.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run diagnostics/block_crps.py
run diagnostics/crps_by_rainfall.py

run diagnostics/spatial_indices.py
run diagnostics/rank_dependence.py
run diagnostics/member_fields.py
run diagnostics/field_diagnostics.py

run diagnostics/table1_contingency.py
run diagnostics/table2_isolated_by_type.py

run diagnostics/vpd_wet_frequency.py
run diagnostics/vpd_dry_cells.py

run diagnostics/audit.py
