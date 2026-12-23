#!/usr/bin/env bash
# Four independent higher-temperature GCMC reference chains.

#SBATCH --job-name=lj_gcmc_t1p6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=outputs/slurm_logs/slurm_lj_gcmc_t1p6_%A_%a.log
#SBATCH --error=outputs/slurm_logs/slurm_lj_gcmc_t1p6_%A_%a.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
feasst_root="${repo_root}/data/software/feasst-0.25.19"
feasst="${feasst_root}/build/bin/feasst"
particle_file="${feasst_root}/particle/lj_new.txt"
export LD_LIBRARY_PATH="${feasst_root}/build/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
dataset_id="feasst_temperature_transfer_t1p6_v1"
data_root="${repo_root}/data/grand_canonical_lj/${dataset_id}"

chain=${SLURM_ARRAY_TASK_ID:?submit as array 0-3}
if ((chain < 0 || chain > 3)); then
  echo "SLURM_ARRAY_TASK_ID=${chain} is out of range" >&2
  exit 2
fi

temperature=1.6
beta=0.625
beta_mu=-2.75
mu=-4.4
num_frames=4096
stride=5000
equilibration_trials=2000000
production_trials=$((num_frames * stride))
seed=$((2026090601 + chain))
run_dir="${data_root}/reference_chain_${chain}"

test -x "${feasst}"
test -f "${particle_file}"
test -f "${data_root}/protocol.json"
mkdir -p "${run_dir}"
input="${run_dir}/input.txt"

cat >"${input}" <<EOF
MonteCarlo
RandomMT19937 seed=${seed}
Configuration cubic_side_length=6.5 particle_type=lj:${particle_file}
Potential Model=LennardJones
Potential VisitModel=LongRangeCorrections
ThermoParams beta=${beta} chemical_potential=${mu}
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
  "split": "reference",
  "chain": ${chain},
  "engine": "FEASST",
  "engine_version": "0.25.19",
  "temperature_reduced": ${temperature},
  "beta_reduced": ${beta},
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
"${feasst}" <"${input}" >feasst.stdout 2>feasst.stderr
echo "Completed T*=${temperature}, beta_mu=${beta_mu}, reference chain ${chain}: ${num_frames} frames"
