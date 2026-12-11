#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
# Re-create the pilot data and seed-17 initialization with the exact recorded
# settings (job 14072321); the verify gate checks them against recorded hashes.
# One retry after a failed download: the partial output is renamed, never deleted
# (the writer refuses an existing directory); the HF cache resumes the shard.
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
export XSA_DATA=data/pilot-v2 XSA_MAX_DOCUMENTS=150000 XSA_MAX_TOKENS=100000000 XSA_MAX_SHARDS=1 XSA_PREPARE_INITIAL=1
test ! -e runs/initial/pilot-s17.pt
if ! bash slurm/prepare.sbatch; then
  if [[ -e runs/initial/pilot-s17.pt ]]; then echo "initialization written; not retrying" >&2; exit 1; fi
  if [[ -e "$XSA_DATA" ]]; then mv "$XSA_DATA" "$XSA_DATA.failed-$SLURM_JOB_ID"; fi
  echo "preparation failed; retrying once" >&2
  sleep 30
  bash slurm/prepare.sbatch
fi
sha256sum data/pilot-v2/manifest.json runs/initial/pilot-s17.pt | tee evidence/mechanism/recreated-inputs.sha256
