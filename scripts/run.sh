#!/bin/bash
# TEMPORARY (red-team iteration): runs all red-team experiments. Restored with git at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/run_all.sh
