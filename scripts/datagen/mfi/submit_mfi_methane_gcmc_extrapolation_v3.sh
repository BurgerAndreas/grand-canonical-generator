#!/usr/bin/env bash
# Collect 15, 20, and 35 bar MFI methane GCMC data with the ml_v2 protocol.

#SBATCH --job-name=mfi_ch4_gcmc_v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=outputs/slurm_logs/slurm_mfi_ch4_gcmc_v3_%A_%a.log
#SBATCH --error=outputs/slurm_logs/slurm_mfi_ch4_gcmc_v3_%A_%a.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
repo_root="$(cd -- "${repo_root}" && pwd)"
cd "${repo_root}"

# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/node_local.sh"

pressures=(15 20 35)
train_chains=12
val_chains=2
pressure_index=${SLURM_ARRAY_TASK_ID:?submit this script as an array}
pressure=${pressures[${pressure_index}]:?array index outside pressure list}

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
data_root="${DATA_ROOT:-${repo_root}/data/grand_canonical_mfi_methane}"

run_chain() {
  local chain=$1 split run_pressure out seed
  if ((chain < train_chains)); then
    split=train
  elif ((chain < train_chains + val_chains)); then
    split=val
  else
    split=test
  fi
  run_pressure=${pressure//./p}
  out="${data_root}/runs/${split}/p_${run_pressure}_bar/chain_${chain}"
  if [[ -f "${out}/COMPLETE" ]]; then
    echo "already complete: ${out}"
    return 0
  fi
  rm -rf "${out}"
  seed=$((202609250000 + pressure_index * 16 + chain))
  uv run --no-sync python scripts/datagen/mfi/generate_mfi_methane_raspa.py run \
    --collection ml_v2 \
    --data-root "${data_root}" \
    --split "${split}" \
    --pressure-bar "${pressure}" \
    --chain "${chain}" \
    --seed "${seed}" \
    --cycles 250000 \
    --initialization-cycles 5000 \
    --movie-every 500 \
    --execute
}

pids=()
for chain in $(seq 0 15); do
  run_chain "${chain}" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
exit "${status}"
