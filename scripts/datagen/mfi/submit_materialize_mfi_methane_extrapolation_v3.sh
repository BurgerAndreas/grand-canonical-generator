#!/usr/bin/env bash
# Materialize the expanded MFI collection and create the extrapolation split.

#SBATCH --job-name=mfi_ch4_mat_v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm_logs/slurm_mfi_ch4_mat_v3_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_mfi_ch4_mat_v3_%j.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
repo_root="$(cd -- "${repo_root}" && pwd)"
cd "${repo_root}"

# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/node_local.sh"
data_root="${DATA_ROOT:-${repo_root}/data/grand_canonical_mfi_methane}"

uv run --no-sync python scripts/datagen/mfi/generate_mfi_methane_raspa.py materialize \
  --collection ml_v2 \
  --data-root "${data_root}" \
  --chains 16 \
  --pressures 0.1 0.3 1 3 10 15 20 30 35 50 70 100
uv run --no-sync python scripts/datagen/mfi/create_mfi_methane_pressure_split.py \
  --data-root "${data_root}" \
  --scheme pressure_extrapolation_v3
uv run --no-sync python scripts/datagen/mfi/validate_mfi_methane_dataset.py \
  --data-root "${data_root}"
