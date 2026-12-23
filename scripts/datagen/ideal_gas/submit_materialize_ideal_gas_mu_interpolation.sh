#!/usr/bin/env bash

#SBATCH --job-name=gc_mu_data_6_10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/slurm_logs/slurm_gc_mu_data_6_10_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_gc_mu_data_6_10_%j.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
cd "${repo_root}"
export PROJECT_ROOT="${repo_root}"
export OMP_NUM_THREADS=4
export UV_CACHE_DIR="${GRAND_CANONICAL_GENERATOR_SCRATCH}/uv"
uv run --no-sync python scripts/datagen/ideal_gas/materialize_ideal_gas_mu_interpolation.py
