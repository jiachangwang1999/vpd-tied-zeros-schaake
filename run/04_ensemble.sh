#!/usr/bin/env bash
# The three orderings of one common calibrated ensemble, and the spatial
# indices of each. Everything downstream reads what this writes.
set -euo pipefail
source "$(dirname "$0")/00_env.sh"

run diagnostics/order_members.py
