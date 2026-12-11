#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=USR1@120
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
seed="${XSA_SEED_VALUE:?}" tag="${XSA_SEED_TAG:?}"
# Fresh runs must have at least the verified walltime; a resume continues from a checkpoint.
if [[ "${XSA_RESUME:-0}" == 1 ]]; then /usr/bin/python3 -m xsa.seeds gate
else /usr/bin/python3 -m xsa.seeds gate --seed "$seed" --tag "$tag" --reserved-seconds "${XSA_RESERVED_SECONDS:?}"; fi
case "$tag" in
  sa) export XSA_ATTENTION=sa XSA_CONFIG=configs/mechanism_sa.json ;;
  xsa) export XSA_ATTENTION=xsa XSA_CONFIG=configs/mechanism_xsa.json ;;
  nmsa) export XSA_ATTENTION=norm_matched_sa XSA_CONFIG=configs/mechanism_nmsa.json ;;
  nrxsa) export XSA_ATTENTION=norm_restored_xsa XSA_CONFIG=configs/mechanism_nrxsa.json ;;
  beta090) export XSA_ATTENTION=partial_xsa XSA_CONFIG=configs/removal_beta090.json ;;
  tau050) export XSA_ATTENTION=alignment_cap XSA_CONFIG=configs/removal_tau050.json ;;
  bmatch)
    # Derive beta from this seed's finished tau=0.5 run (frozen rule; reused on resume).
    OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" srun .venv/bin/python -m xsa.seeds derive-beta --seed "$seed"
    export XSA_ATTENTION=partial_xsa XSA_CONFIG="evidence/seeds/derived/bmatch-s$seed.json" ;;
  *) echo "unknown tag $tag" >&2; exit 2 ;;
esac
# xsa.train --seed sets seed, data_seed = seed + 1000 and eval_seed 2017.
export XSA_SEED="$seed" XSA_INITIAL_STATE="runs/initial/pilot-s$seed.pt" XSA_DATA=data/pilot-v2
export XSA_OUTPUT="runs/seeds-$tag-s$seed" XSA_POST_EVALUATE=1
bash slurm/train.sbatch
# Exit nonzero unless all 2048 updates were trained with the frozen seed and parameter,
# then drop the crash-recovery copy (hash recorded; final checkpoint kept).
/usr/bin/python3 -m xsa.seeds complete --seed "$seed" --tag "$tag"
/usr/bin/python3 -m xsa.seeds drop-backup --seed "$seed" --tag "$tag"
