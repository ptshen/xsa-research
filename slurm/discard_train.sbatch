#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=USR1@120
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
seed="${XSA_DISCARD_SEED:?}" tag="${XSA_DISCARD_TAG:?}"
# Fresh runs must have at least the verified walltime; a resume continues from a checkpoint.
if [[ "${XSA_RESUME:-0}" == 1 ]]; then /usr/bin/python3 -m xsa.discard gate
else /usr/bin/python3 -m xsa.discard gate --seed "$seed" --tag "$tag" --reserved-seconds "${XSA_RESERVED_SECONDS:?}"; fi
case "$tag" in
  sanull) export XSA_ATTENTION=sa_null ;;
  xsanull) export XSA_ATTENTION=xsa_null ;;
  xsaprev) export XSA_ATTENTION=xsa_prev ;;
  *) echo "unknown tag $tag" >&2; exit 2 ;;
esac
# xsa.train --seed sets seed, data_seed = seed + 1000 and eval_seed 2017.
export XSA_CONFIG="configs/discard_$tag.json" XSA_SEED="$seed" XSA_INITIAL_STATE="runs/initial/pilot-s$seed.pt"
export XSA_DATA=data/pilot-v2 XSA_OUTPUT="runs/discard-$tag-s$seed" XSA_POST_EVALUATE=1
bash slurm/train.sbatch
/usr/bin/python3 -m xsa.discard complete --seed "$seed" --tag "$tag"
/usr/bin/python3 -m xsa.discard drop-backup --seed "$seed" --tag "$tag"
