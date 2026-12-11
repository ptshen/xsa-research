#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=USR1@120
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
# Fresh runs must have at least the verified walltime; a resume continues from a checkpoint.
if [[ "${XSA_RESUME:-0}" == 1 ]]; then /usr/bin/python3 -m xsa.removal gate
else /usr/bin/python3 -m xsa.removal gate --tag "$XSA_REM_TAG" --reserved-seconds "${XSA_RESERVED_SECONDS:?}"; fi
case "$XSA_REM_TAG" in
  tau050|tau060) export XSA_ATTENTION=alignment_cap XSA_CONFIG="configs/removal_${XSA_REM_TAG}.json" ;;
  beta050|beta075|beta090) export XSA_ATTENTION=partial_xsa XSA_CONFIG="configs/removal_${XSA_REM_TAG}.json" ;;
  bmatch)
    # Derive beta from the finished tau=0.5 run (predeclared rule; reused on resume).
    OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" srun .venv/bin/python -m xsa.removal derive-beta
    export XSA_ATTENTION=partial_xsa XSA_CONFIG=evidence/removal/derived/removal_bmatch.json ;;
  *) echo "unknown tag $XSA_REM_TAG" >&2; exit 2 ;;
esac
export XSA_SEED=17 XSA_INITIAL_STATE=runs/initial/pilot-s17.pt XSA_DATA=data/pilot-v2
export XSA_OUTPUT="runs/removal-${XSA_REM_TAG}-s17" XSA_POST_EVALUATE=1
bash slurm/train.sbatch
# Exit nonzero unless all 2048 updates were trained with the frozen parameter.
/usr/bin/python3 -m xsa.removal complete --tag "$XSA_REM_TAG"
