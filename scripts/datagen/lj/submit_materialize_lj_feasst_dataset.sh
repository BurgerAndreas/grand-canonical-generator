#!/usr/bin/env bash
# Materialize FEASST LJ chains into Grand-Canonical Generator .pt archives.
# Default: train+val. Pass "test" only after held-out chains exist.

#SBATCH --job-name=lj_materialize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm_logs/slurm_lj_materialize_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_lj_materialize_%j.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
cd "${repo_root}"
source "${repo_root}/setup_cuda.sh"
export PROJECT_ROOT="${repo_root}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

splits="${1:-train val}"
# shellcheck disable=SC2086
uv run --no-sync python scripts/datagen/lj/materialize_lj_feasst_dataset.py --splits ${splits}
