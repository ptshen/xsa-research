#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/xsa-research}"
.venv/bin/python scripts/local_pilot.py summarize --output "${XSA_OUTPUT:-runs/cpu-pilot}"
