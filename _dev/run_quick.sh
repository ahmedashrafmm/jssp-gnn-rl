#!/usr/bin/env bash
# End-to-end smoke test: build the notebook and run every code cell with tiny budgets.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python _dev/build_nb.py
MPLBACKEND=Agg JSSP_QUICK=1 .venv/bin/python _dev/flat.py
