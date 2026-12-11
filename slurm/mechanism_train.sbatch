#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=USR1@120
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
# Fresh runs must have at least the verified walltime; a resume continues from a checkpoint.
if [[ "${XSA_RESUME:-0}" == 1 ]]; then /usr/bin/python3 -m xsa.mechanism gate
else /usr/bin/python3 -m xsa.mechanism gate --tag "$XSA_MECH_TAG" --reserved-seconds "${XSA_RESERVED_SECONDS:?}"; fi
case "$XSA_MECH_TAG" in
  sa) export XSA_ATTENTION=sa ;;
  xsa) export XSA_ATTENTION=xsa ;;
  nmsa) export XSA_ATTENTION=norm_matched_sa ;;
  nrxsa) export XSA_ATTENTION=norm_restored_xsa ;;
  *) echo "unknown tag $XSA_MECH_TAG" >&2; exit 2 ;;
esac
export XSA_CONFIG="configs/mechanism_${XSA_MECH_TAG}.json" XSA_SEED=17
export XSA_INITIAL_STATE=runs/initial/pilot-s17.pt XSA_DATA=data/pilot-v2
export XSA_OUTPUT="runs/mechanism-${XSA_MECH_TAG}-s17" XSA_POST_EVALUATE=1
bash slurm/train.sbatch
# Exit nonzero unless all 2048 updates were trained (an early clean stop exits 0).
/usr/bin/python3 -m xsa.mechanism complete --tag "$XSA_MECH_TAG"
