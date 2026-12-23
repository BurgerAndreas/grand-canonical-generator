#!/usr/bin/env bash

#SBATCH --job-name=lj_morph_mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm_logs/slurm_lj_morph_materialize_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_lj_morph_materialize_%j.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
cd "${repo_root}"
source "${repo_root}/setup_cuda.sh"
export PROJECT_ROOT="${repo_root}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

uv run --no-sync python scripts/datagen/lj/materialize_lj_feasst_mu_grid.py \
  --dataset-id feasst_mu_grid_v1 \
  --splits train val
