#!/bin/bash
# One CPU pilot run: XSA_VARIANT at XSA_SEED (optionally XSA_FROM_LAYER for late-only exclusion).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/xsa-research}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" PYTHONUNBUFFERED=1
extra=()
[[ -n "${XSA_FROM_LAYER:-}" ]] && extra+=(--exclusion-from-layer "$XSA_FROM_LAYER")
[[ -n "${XSA_UPDATES:-}" ]] && extra+=(--updates "$XSA_UPDATES")
.venv/bin/python scripts/local_pilot.py run --config "${XSA_CONFIG:-configs/local_pilot.json}" --data "${XSA_DATA:-data/cpu-pilot}" --output "${XSA_OUTPUT:-runs/cpu-pilot}" \
    --device cpu --variants "${XSA_VARIANT:?}" --seeds "${XSA_SEED:?}" --no-summary "${extra[@]}"
