#!/usr/bin/env bash

#SBATCH --job-name=gc_ideal_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=outputs/slurm_logs/slurm_gc_ideal_data_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_gc_ideal_data_%j.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
cd "${repo_root}"
source "${repo_root}/setup_cuda.sh"
export PROJECT_ROOT="${repo_root}"
export OMP_NUM_THREADS=4

uv run --no-sync python scripts/datagen/ideal_gas/materialize_ideal_gas_dataset.py
