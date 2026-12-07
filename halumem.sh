#!/bin/bash
#SBATCH -A cmsc848n-class
#SBATCH -J halumem
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH -t 12:00:00
#SBATCH --mem=32G
#SBATCH -o %x-%j.out

# Submit from the RegMem checkout with an already prepared Python environment.
# Example: sbatch --array=0-19 halumem.sh --arm probes extract extract-exc summarize regmem trustmem --budget 2000
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    has_instance=0
    for arg in "$@"; do
        if [[ "$arg" == --instance ]]; then has_instance=1; break; fi
    done
    if [[ $has_instance == 0 ]]; then
        set -- --instance "$SLURM_ARRAY_TASK_ID" "$@"
    fi
fi
python run_halumem.py "$@"
