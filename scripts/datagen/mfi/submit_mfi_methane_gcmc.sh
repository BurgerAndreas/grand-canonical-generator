#!/usr/bin/env bash
# CPU array for rigid silicalite-1 + methane GCMC.
#
# Full collection: 9 pressures x 2 chains x 3 splits = 54 tasks:
#   sbatch --array=0-53 scripts/datagen/mfi/submit_mfi_methane_gcmc.sh
# Smoke collection (one chain at three pressures):
#   MFI_GCMC_MODE=smoke sbatch --array=0-2 scripts/datagen/mfi/submit_mfi_methane_gcmc.sh

#SBATCH --job-name=mfi_ch4_gcmc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm_logs/slurm_mfi_ch4_gcmc_%A_%a.log
#SBATCH --error=outputs/slurm_logs/slurm_mfi_ch4_gcmc_%A_%a.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
repo_root=$(cd "${repo_root}" && pwd)
cd "${repo_root}"

task=${SLURM_ARRAY_TASK_ID:?submit this script as a Slurm array}
pressures=(0.1 0.3 1 3 10 30 50 70 100)
splits=(train val test)
mode=${MFI_GCMC_MODE:-full}

if [[ "${mode}" == smoke ]]; then
  pressures=(0.1 1 10)
  splits=(train)
  chains=1
  cycles=1000
  init_cycles=200
  movie_every=100
else
  chains=2
  cycles=25000
  init_cycles=5000
  movie_every=500
fi

per_split=$(( ${#pressures[@]} * chains ))
split_index=$(( task / per_split ))
local_index=$(( task % per_split ))
pressure_index=$(( local_index / chains ))
chain=$(( local_index % chains ))
split=${splits[${split_index}]:-}
pressure=${pressures[${pressure_index}]:-}
if [[ -z "${split}" || -z "${pressure}" ]]; then
  echo "array index ${task} is outside the ${mode} collection" >&2
  exit 2
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
seed=$((2026081600 + task))

run_pressure=${pressure//./p}
rm -f "data/grand_canonical_mfi_methane_small/runs/${split}/p_${run_pressure}_bar/chain_${chain}/COMPLETE"

uv run python scripts/datagen/mfi/generate_mfi_methane_raspa.py run \
  --split "${split}" --pressure-bar "${pressure}" --chain "${chain}" \
  --seed "${seed}" --cycles "${cycles}" \
  --initialization-cycles "${init_cycles}" --movie-every "${movie_every}" --execute
