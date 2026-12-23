#!/usr/bin/env bash
# ML-scale rigid silicalite-1 + methane GCMC collection.
#
# 9 pressures x 16 independent chains = 144 tasks:
#   train chains 0-11, val 12-13, test 14-15
# 5,000 initialization + 250,000 production cycles
# Movie every 500 cycles -> 500 sparsely saved production frames per chain
#
#   sbatch scripts/datagen/mfi/submit_mfi_methane_gcmc_ml.sh

#SBATCH --job-name=mfi_ch4_gcmc_ml
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --array=0-143%32
#SBATCH --output=outputs/slurm_logs/slurm_mfi_ch4_gcmc_ml_%A_%a.log
#SBATCH --error=outputs/slurm_logs/slurm_mfi_ch4_gcmc_ml_%A_%a.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
repo_root=$(cd "${repo_root}" && pwd)
cd "${repo_root}"

task=${SLURM_ARRAY_TASK_ID:?submit this script as a Slurm array}
pressures=(0.1 0.3 1 3 10 30 50 70 100)
chains_per_pressure=16
train_chains=12
val_chains=2
cycles=250000
init_cycles=5000
movie_every=500
data_root="${DATA_ROOT:-${repo_root}/data/grand_canonical_mfi_methane}"

pressure_index=$(( task / chains_per_pressure ))
chain=$(( task % chains_per_pressure ))
pressure=${pressures[${pressure_index}]:-}
if [[ -z "${pressure}" ]]; then
  echo "array index ${task} is outside the ml_v2 collection" >&2
  exit 2
fi
if (( chain < train_chains )); then
  split=train
elif (( chain < train_chains + val_chains )); then
  split=val
else
  split=test
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
seed=$((202608172000 + task))

run_pressure=${pressure//./p}
out="${data_root}/runs/${split}/p_${run_pressure}_bar/chain_${chain}"
if [[ -f "${out}/COMPLETE" ]]; then
  echo "already complete: ${out}"
  exit 0
fi
rm -rf "${out}"

uv run python scripts/datagen/mfi/generate_mfi_methane_raspa.py run \
  --collection ml_v2 \
  --data-root "${data_root}" \
  --split "${split}" --pressure-bar "${pressure}" --chain "${chain}" \
  --seed "${seed}" --cycles "${cycles}" \
  --initialization-cycles "${init_cycles}" --movie-every "${movie_every}" --execute
