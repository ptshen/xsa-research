#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HF_HOME="$PWD/cache/huggingface" TIKTOKEN_CACHE_DIR="$PWD/cache/tiktoken"
nvidia-smi
# Per-seed initializations, same procedure as seed 17 (the writer refuses to overwrite).
for seed in 29 43; do
  if [[ ! -e "runs/initial/pilot-s$seed.pt" ]]; then
    .venv/bin/python -m xsa.initialize --config configs/pilot.json --seed "$seed" --output "runs/initial/pilot-s$seed.pt"
  fi
done
out="runs/seeds-verification-$SLURM_JOB_ID"
mkdir -p "$out"
srun .venv/bin/python -m pytest -q --basetemp "$out/tests" --junitxml "$out/tests.xml" | tee "$out/tests.txt"
cp "$out/tests.xml" "$out/tests.txt" evidence/seeds/
# Test temporaries are fixture-only; remove them so they do not count against the storage cap.
rm -rf "$out/tests"
srun .venv/bin/python -m xsa.seeds verify --test-xml "$out/tests.xml"
