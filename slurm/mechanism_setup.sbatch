#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
# Fresh environment for this account from the committed cluster lock (Python 3.11.5,
# torch 2.10.0+cu128). Lives outside the project so it does not count against the
# project storage cap; .venv is a symlink. The downstream harness is not installed.
set -euo pipefail
cd "${XSA_ROOT:-$HOME/algollms/xsa}"
venv="${XSA_VENV:?XSA_VENV required}"
module load anaconda/2023.09
python --version
mkdir -p "$(dirname "$venv")"
# A directory left by an interrupted setup is reused; .venv marks completion.
test ! -e .venv
python -m venv "$venv"
grep -v '^lm_eval' requirements-insomnia.lock.txt > "logs/requirements-mechanism-$SLURM_JOB_ID.txt"
"$venv/bin/python" -m pip install --no-cache-dir --timeout 120 --retries 10 -r "logs/requirements-mechanism-$SLURM_JOB_ID.txt"
ln -s "$venv" .venv
.venv/bin/python -m pip freeze > evidence/mechanism/cluster-environment.lock.txt
.venv/bin/python -c 'import torch,numpy,tiktoken,matplotlib,pytest,pyarrow; print(torch.__version__,torch.version.cuda,numpy.__version__,tiktoken.__version__,matplotlib.__version__,pytest.__version__,pyarrow.__version__)'
