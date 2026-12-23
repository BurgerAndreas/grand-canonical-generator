#!/usr/bin/env bash
# Recreate frame-aligned RASPA2 energy archives from the stored raw runs.

#SBATCH --job-name=mfi_raspa_energy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/slurm_logs/slurm_mfi_raspa_energy_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_mfi_raspa_energy_%j.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
repo_root=$(cd "${repo_root}" && pwd)
cd "${repo_root}"
source "${repo_root}/scripts/slurm/node_local.sh"

for data_root in \
  data/grand_canonical_mfi_methane_small \
  data/grand_canonical_mfi_methane
do
  uv run --no-sync python scripts/datagen/mfi/recompute_mfi_methane_raspa_energies.py \
    --data-root "${data_root}"
done
