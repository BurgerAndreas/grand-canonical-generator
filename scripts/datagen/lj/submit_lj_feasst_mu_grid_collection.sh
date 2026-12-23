#!/usr/bin/env bash
# Multi-μ FEASST GCMC collection for feasst_small_mu_grid_v1 (train + val).
#
# Array layout (12 tasks): for each of 4 chemical potentials,
#   0: train_chain_0 (8192 frames)
#   1: train_chain_1 (8192 frames)
#   2: val_chain_0   (4096 frames)
#
# Held-out test: scripts/datagen/lj/submit_lj_feasst_mu_grid_test.sh
# Protocol: data/grand_canonical_lj/feasst_small_mu_grid_v1/protocol.json
#
# Submit:
#   sbatch --partition="${GCG_CPU_PARTITION}" --array=0-11 \
#     scripts/datagen/lj/submit_lj_feasst_mu_grid_collection.sh

#SBATCH --job-name=lj_mu_grid_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm_logs/slurm_lj_mu_grid_data_%A_%a.log
#SBATCH --error=outputs/slurm_logs/slurm_lj_mu_grid_data_%A_%a.err

set -euo pipefail

REPO_ROOT="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
FEASST_ROOT="${REPO_ROOT}/data/software/feasst-0.25.19"
FEASST="${FEASST_ROOT}/build/bin/feasst"
PARTICLE_FILE="${FEASST_ROOT}/particle/lj_new.txt"
DATA_ROOT="${REPO_ROOT}/data/grand_canonical_lj/feasst_small_mu_grid_v1"

MU_TAGS=(m5p625 m4p875 m4p5 m4p125)
MU_VALUES=(-5.625 -4.875 -4.5 -4.125)
BETA_MU_VALUES=(-3.75 -3.25 -3.0 -2.75)

task_id=${SLURM_ARRAY_TASK_ID:?submit with --array=0-11}
state_idx=$((task_id / 3))
local_idx=$((task_id % 3))
if (( state_idx < 0 || state_idx >= ${#MU_TAGS[@]} )); then
  echo "task_id=${task_id} out of range for ${#MU_TAGS[@]} states" >&2
  exit 2
fi

mu_tag=${MU_TAGS[state_idx]}
mu=${MU_VALUES[state_idx]}
beta_mu=${BETA_MU_VALUES[state_idx]}

# These are dataset-protocol RNG seeds, not model-training seeds. Keep the
# train and validation ranges disjoint from each other and from held-out test.
if (( local_idx < 2 )); then
  split=train
  chain=${local_idx}
  num_frames=8192
  seed=$((2026080200 + state_idx * 10 + chain))
else
  split=val
  chain=0
  num_frames=4096
  seed=$((2026080250 + state_idx * 10))
fi

stride=5000
equilibration_trials=2000000
production_trials=$((num_frames * stride))
run_dir="${DATA_ROOT}/state_${mu_tag}/${split}_chain_${chain}"

if [[ ! -x "${FEASST}" ]]; then
  echo "Missing FEASST executable: ${FEASST}" >&2
  exit 2
fi
test -f "${DATA_ROOT}/protocol.json"

mkdir -p "${run_dir}"
input="${run_dir}/input.txt"

cat > "${input}" <<EOF
MonteCarlo
RandomMT19937 seed=${seed}
Configuration cubic_side_length=6.5 particle_type=lj:${PARTICLE_FILE}
Potential Model=LennardJones
Potential VisitModel=LongRangeCorrections
ThermoParams beta=0.6666666666666666 chemical_potential=${mu}
Metropolis
TrialTranslate weight=1 tunable_param=0.2
TrialAddRemove weight=2 particle_type=lj
Tune
CheckEnergy trials_per_update=1000000 decimal_places=6
Run num_trials=${equilibration_trials}
Remove name=Tune
Log output_file=${run_dir}/observables.csv trials_per_write=${stride}
NumParticles output_file=${run_dir}/num_particles_summary.csv trials_per_update=10 trials_per_write=1000000
Energy output_file=${run_dir}/energy_summary.csv trials_per_update=10 trials_per_write=1000000
Movie output_file=${run_dir}/trajectory.xyz trials_per_write=${stride}
Run num_trials=${production_trials}
EOF

cat > "${run_dir}/metadata.json" <<EOF
{
  "schema_version": 1,
  "dataset_id": "feasst_small_mu_grid_v1",
  "state_tag": "${mu_tag}",
  "split": "${split}",
  "chain": ${chain},
  "engine": "FEASST",
  "engine_version": "0.25.19",
  "temperature_reduced": 1.5,
  "beta_reduced": 0.6666666666666666,
  "chemical_potential_reduced": ${mu},
  "beta_chemical_potential": ${beta_mu},
  "cubic_box_length_reduced": 6.5,
  "lj_sigma": 1.0,
  "lj_epsilon": 1.0,
  "lj_cutoff": 3.0,
  "long_range_corrections": true,
  "lj_shifted": false,
  "energy_convention": "FEASST truncated LennardJones (rc*=3) + LongRangeCorrections; total=observables.energy",
  "equilibration_trials": ${equilibration_trials},
  "production_trials": ${production_trials},
  "trajectory_stride_trials": ${stride},
  "requested_frames": ${num_frames},
  "seed": ${seed}
}
EOF

cd "${run_dir}"
"${FEASST}" < "${input}" > feasst.stdout 2> feasst.stderr
echo "Completed state=${mu_tag} ${split} chain ${chain}: ${num_frames} frames in ${run_dir}"
