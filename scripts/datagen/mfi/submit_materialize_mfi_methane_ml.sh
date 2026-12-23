#!/usr/bin/env bash
# Materialize and validate the ml_v2 MFI methane collection after the GCMC array.

#SBATCH --job-name=mfi_ch4_mat_ml
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm_logs/slurm_mfi_ch4_mat_ml_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_mfi_ch4_mat_ml_%j.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
repo_root=$(cd "${repo_root}" && pwd)
cd "${repo_root}"
source "${repo_root}/scripts/slurm/node_local.sh"
export UV_CACHE_DIR="${GRAND_CANONICAL_GENERATOR_SCRATCH}/uv"
data_root="${DATA_ROOT:-${repo_root}/data/grand_canonical_mfi_methane}"

uv run --no-sync pytest tests/dataset/test_mfi_pdb_movie.py
uv run --no-sync python scripts/datagen/mfi/generate_mfi_methane_raspa.py materialize \
  --collection ml_v2 --data-root "${data_root}" --chains 16
uv run --no-sync python scripts/datagen/mfi/create_mfi_methane_pressure_split.py \
  --data-root "${data_root}" --scheme pressure_heldout_v2
uv run --no-sync python scripts/datagen/mfi/validate_mfi_methane_dataset.py --data-root "${data_root}"
