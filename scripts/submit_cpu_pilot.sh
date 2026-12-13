#!/bin/bash
# Submit the CPU pilot on Insomnia: setup -> one job per (variant, seed) -> summary.
# Usage: bash scripts/submit_cpu_pilot.sh            (defaults below; override with env vars)
set -euo pipefail
cd "${XSA_ROOT:-$HOME/xsa-research}"
ACCOUNT="${XSA_ACCOUNT:-free}" PARTITION="${XSA_PARTITION:-burst}"
CPUS="${XSA_CPUS:-16}" MEM="${XSA_MEM:-24G}" TRAIN_TIME="${XSA_TRAIN_TIME:-06:00:00}"
VARIANTS="${XSA_VARIANTS:-sa xsa sa_maskself sa_maskself_null sa_zeroself xsa_maskself_null}"
SEEDS="${XSA_SEEDS:-17 29}"
export XSA_OUTPUT="${XSA_OUTPUT:-runs/cpu-pilot}" XSA_SEEDS="$SEEDS"
mkdir -p logs
common=(--parsable --no-requeue --account "$ACCOUNT" --partition "$PARTITION" --export ALL)
if [[ "${XSA_SKIP_SETUP:-0}" == 1 ]]; then
  after=()   # venv, data and initializations already exist
else
  setup=$(sbatch "${common[@]}" --job-name xsa-cpu-setup --cpus-per-task 4 --mem 16G --time 02:00:00 \
          --output logs/cpu-setup-%j.log slurm/cpu_pilot_setup.sbatch)
  echo "setup $setup"; after=(--dependency "afterok:$setup")
fi
ids=()
for seed in $SEEDS; do
  for variant in $VARIANTS; do
    id=$(XSA_VARIANT="$variant" XSA_SEED="$seed" sbatch "${common[@]}" "${after[@]}" \
         --job-name "xsa-cpu-$variant-s$seed" --cpus-per-task "$CPUS" --mem "$MEM" --time "$TRAIN_TIME" \
         --output "logs/cpu-$variant-s$seed-%j.log" slurm/cpu_pilot_train.sbatch)
    echo "$variant seed $seed: $id"; ids+=("$id")
  done
done
deps=$(IFS=:; echo "${ids[*]}")
[[ -n "${XSA_EXTRA_DEPS:-}" ]] && deps="$deps:$XSA_EXTRA_DEPS"
if [[ "${XSA_ANALYSIS:-0}" == 1 ]]; then
  final=$(sbatch "${common[@]}" --dependency "afterany:$deps" --job-name xsa-cpu-analysis --cpus-per-task 8 \
          --mem 16G --time 01:00:00 --output logs/cpu-analysis-%j.log slurm/cpu_pilot_analysis.sbatch)
  echo "analysis + summary $final  ->  $XSA_OUTPUT/analysis-s${XSA_ANALYSIS_SEED:-29}.md, $XSA_OUTPUT/summary.md"
else
  summary=$(sbatch "${common[@]}" --dependency "afterany:$deps" --job-name xsa-cpu-summary --cpus-per-task 1 \
            --mem 4G --time 00:10:00 --output logs/cpu-summary-%j.log slurm/cpu_pilot_summarize.sbatch)
  echo "summary $summary  ->  $XSA_OUTPUT/summary.md"
fi
