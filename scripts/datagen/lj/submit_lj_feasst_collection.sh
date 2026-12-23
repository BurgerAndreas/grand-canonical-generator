#!/usr/bin/env bash
# Collect 100,000 independent-chain FEASST frames at each of four LJ mu values.
#
# Array layout (24 tasks): five 20k-frame train chains and one 4k validation
# chain per state. Keep the concurrency at ten to respect the cluster QOS.

#SBATCH --job-name=lj_morph_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-23
#SBATCH --output=outputs/slurm_logs/slurm_lj_morph_data_%A_%a.log
#SBATCH --error=outputs/slurm_logs/slurm_lj_morph_data_%A_%a.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
feasst_root="${repo_root}/data/software/feasst-0.25.19"
feasst="${feasst_root}/build/bin/feasst"
particle_file="${feasst_root}/particle/lj_new.txt"
dataset_id=feasst_mu_grid_v1
data_root="${repo_root}/data/grand_canonical_lj/${dataset_id}"

mu_tags=(m5p625 m4p875 m4p5 m4p125)
mu_values=(-5.625 -4.875 -4.5 -4.125)
beta_mu_values=(-3.75 -3.25 -3.0 -2.75)

task_id=${SLURM_ARRAY_TASK_ID:?submit as an array}
state_idx=$((task_id / 6))
local_idx=$((task_id % 6))
if ((state_idx < 0 || state_idx >= ${#mu_tags[@]})); then
  echo "SLURM_ARRAY_TASK_ID=${task_id} is out of range" >&2
  exit 2
fi

mu_tag=${mu_tags[state_idx]}
mu=${mu_values[state_idx]}
beta_mu=${beta_mu_values[state_idx]}
if ((local_idx < 5)); then
  split=train
  chain=${local_idx}
  num_frames=20000
  seed=$((2026080400 + state_idx * 20 + chain))
else
  split=val
  chain=0
  num_frames=4096
  seed=$((2026080500 + state_idx * 20))
fi

stride=5000
equilibration_trials=2000000
production_trials=$((num_frames * stride))
run_dir="${data_root}/state_${mu_tag}/${split}_chain_${chain}"

test -x "${feasst}"
test -f "${data_root}/protocol.json"
mkdir -p "${run_dir}"
input="${run_dir}/input.txt"

cat >"${input}" <<EOF
MonteCarlo
RandomMT19937 seed=${seed}
Configuration cubic_side_length=6.5 particle_type=lj:${particle_file}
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

cat >"${run_dir}/metadata.json" <<EOF
{
  "schema_version": 1,
  "dataset_id": "${dataset_id}",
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
  "equilibration_trials": ${equilibration_trials},
  "production_trials": ${production_trials},
  "trajectory_stride_trials": ${stride},
  "requested_frames": ${num_frames},
  "seed": ${seed}
}
EOF

cd "${run_dir}"
"${feasst}" <"${input}" >feasst.stdout 2>feasst.stderr
echo "Completed ${mu_tag} ${split} chain ${chain}: ${num_frames} frames"
