#!/usr/bin/env bash
# Collect four independent 8,192-frame GCMC chains for Figure 2 at beta*mu=-3.5.
#
# Submit:
#   sbatch --partition="${GCG_CPU_PARTITION}" --array=0-3 \
#     scripts/datagen/lj/submit_lj_figure2_gcmc_32k.sh

#SBATCH --job-name=lj_fig2_gcmc32k
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm_lj_figure2_gcmc_32k_%A_%a.log
#SBATCH --error=outputs/slurm_lj_figure2_gcmc_32k_%A_%a.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
source "${repo_root}/scripts/slurm/node_local.sh"
feasst_root="${repo_root}/data/software/feasst-0.25.19"
feasst="${feasst_root}/build/bin/feasst"
particle_file="${feasst_root}/particle/lj_new.txt"
dataset_id="${GCMC_DATASET_ID:-feasst_figure2_gcmc_32k_v1}"
state_tag="${GCMC_STATE_TAG:-m5p25}"
chemical_potential="${GCMC_CHEMICAL_POTENTIAL:--5.25}"
beta_mu="${GCMC_BETA_MU:--3.5}"
seed_base="${GCMC_SEED_BASE:-2026092100}"
data_root="${repo_root}/data/grand_canonical_lj/${dataset_id}"
export LD_LIBRARY_PATH="${feasst_root}/build/lib:${LD_LIBRARY_PATH:-}"

chain=${SLURM_ARRAY_TASK_ID:?submit with --array=0-3}
if (( chain < 0 || chain > 3 )); then
  echo "chain=${chain} is outside 0-3" >&2
  exit 2
fi

num_frames=8192
stride=5000
equilibration_trials=2000000
production_trials=$((num_frames * stride))
seed=$((seed_base + chain))
run_dir="${data_root}/state_${state_tag}/reference_chain_${chain}"

if [[ ! -x "${feasst}" ]]; then
  echo "Missing FEASST executable: ${feasst}" >&2
  exit 2
fi

mkdir -p "${run_dir}"
input="${run_dir}/input.txt"

cat > "${input}" <<EOF
MonteCarlo
RandomMT19937 seed=${seed}
Configuration cubic_side_length=6.5 particle_type=lj:${particle_file}
Potential Model=LennardJones
Potential VisitModel=LongRangeCorrections
ThermoParams beta=0.6666666666666666 chemical_potential=${chemical_potential}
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
  "dataset_id": "${dataset_id}",
  "state_tag": "${state_tag}",
  "split": "reference",
  "chain": ${chain},
  "engine": "FEASST",
  "engine_version": "0.25.19",
  "temperature_reduced": 1.5,
  "beta_reduced": 0.6666666666666666,
  "chemical_potential_reduced": ${chemical_potential},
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
  "seed": ${seed},
  "purpose": "Independent high-statistics GCMC reference for ICLR Figure 2"
}
EOF

cd "${run_dir}"
"${feasst}" < "${input}" > feasst.stdout 2> feasst.stderr
echo "Completed Figure 2 GCMC reference chain ${chain}: ${num_frames} frames"
