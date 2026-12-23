#!/usr/bin/env bash
# Write the default pressure_heldout_v2 manifest for the ML archive.

#SBATCH --job-name=mfi_ch4_split_v2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=outputs/slurm_logs/slurm_mfi_ch4_split_v2_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_mfi_ch4_split_v2_%j.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
repo_root=$(cd "${repo_root}" && pwd)
cd "${repo_root}"
data_root="${DATA_ROOT:-${repo_root}/data/grand_canonical_mfi_methane}"

uv run python scripts/datagen/mfi/create_mfi_methane_pressure_split.py \
  --data-root "${data_root}" --scheme pressure_heldout_v2
