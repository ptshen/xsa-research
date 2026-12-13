#!/bin/bash
# Per-layer residual / sink analysis on every kept checkpoint of XSA_ANALYSIS_SEED, then a fresh summary.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/xsa-research}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1
out="${XSA_OUTPUT:-runs/cpu-pilot}" seed="${XSA_ANALYSIS_SEED:-29}"
.venv/bin/python scripts/sink_analysis.py --data "${XSA_DATA:-data/cpu-pilot}" \
    --checkpoints $(ls "$out"/s"$seed"/*/checkpoint.pt) --output "$out/analysis-s$seed.json" --windows "${XSA_WINDOWS:-32}"
.venv/bin/python scripts/local_pilot.py summarize --output "$out"
