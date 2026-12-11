#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=USR1@120
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
seed="${XSA_GRID_SEED:?}" tag="${XSA_GRID_TAG:?}"
# Fresh runs must have at least the verified walltime; a resume continues from a checkpoint.
if [[ "${XSA_RESUME:-0}" == 1 ]]; then /usr/bin/python3 -m xsa.grid gate
else /usr/bin/python3 -m xsa.grid gate --seed "$seed" --tag "$tag" --reserved-seconds "${XSA_RESERVED_SECONDS:?}"; fi
case "$tag" in
  tau005|tau010|tau020|tau035) export XSA_ATTENTION=alignment_cap ;;
  gam025|gam100|gam400) export XSA_ATTENTION=inverse_gate ;;
  *) echo "unknown tag $tag" >&2; exit 2 ;;
esac
# xsa.train --seed sets seed, data_seed = seed + 1000 and eval_seed 2017.
export XSA_CONFIG="configs/grid_$tag.json" XSA_SEED="$seed" XSA_INITIAL_STATE="runs/initial/pilot-s$seed.pt"
export XSA_DATA=data/pilot-v2 XSA_OUTPUT="runs/grid-$tag-s$seed" XSA_POST_EVALUATE=1
bash slurm/train.sbatch
# Exit nonzero unless all 2048 updates were trained with the frozen seed and parameter,
# then drop the crash-recovery copy (hash recorded; final checkpoint kept).
/usr/bin/python3 -m xsa.grid complete --seed "$seed" --tag "$tag"
/usr/bin/python3 -m xsa.grid drop-backup --seed "$seed" --tag "$tag"
