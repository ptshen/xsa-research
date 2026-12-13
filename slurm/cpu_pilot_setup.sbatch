#!/bin/bash
# CPU pilot setup on Insomnia: venv (CPU torch), self-exclusion tests, FineWeb prefix, shared inits.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
set -eo pipefail
cd "${XSA_ROOT:-$HOME/xsa-research}"
source /etc/profile >/dev/null 2>&1 || true
module load anaconda/2023.09
set -u
export HF_HOME="$PWD/cache/huggingface" TIKTOKEN_CACHE_DIR="$PWD/cache/tiktoken" PYTHONUNBUFFERED=1
if [[ ! -x .venv/bin/python ]]; then
  python -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -q numpy==2.3.5 tiktoken==0.9.0 huggingface-hub==0.36.0 pyarrow==22.0.0 pytest==8.4.1
fi
.venv/bin/python -m pytest -q tests/test_self_exclusion.py tests/test_model.py
data="${XSA_DATA:-data/cpu-pilot}"
if [[ ! -f "$data/manifest.json" ]]; then
  # One pinned FineWeb sample-100BT shard; tokenize only a prefix. ~60M tokens gives ~110 val windows.
  limits=(--max-documents "${XSA_MAX_DOCUMENTS:-400000}" --max-shards 1)
  [[ "${XSA_MAX_TOKENS:-60000000}" != none ]] && limits+=(--max-tokens "${XSA_MAX_TOKENS:-60000000}")
  .venv/bin/python -m xsa.data fineweb --output "$data" "${limits[@]}"
fi
.venv/bin/python -m xsa.data validate --output "$data" >/dev/null
.venv/bin/python scripts/local_pilot.py init --config "${XSA_CONFIG:-configs/local_pilot.json}" --output "${XSA_OUTPUT:-runs/cpu-pilot}" --seeds ${XSA_SEEDS:-17 29}
