#!/bin/bash
# Collect four independent FEASST chains at five high LJ chemical potentials.

#SBATCH --job-name=lj_high_mu_ref
#SBATCH --array=0-19
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm_lj_high_mu_reference_%A_%a.log
#SBATCH --error=outputs/slurm_lj_high_mu_reference_%A_%a.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:?}}"
# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/node_local.sh"

feasst_root="${repo_root}/data/software/feasst-0.25.19"
feasst="${feasst_root}/build/bin/feasst"
particle_file="${feasst_root}/particle/lj_new.txt"
export LD_LIBRARY_PATH="${feasst_root}/build/lib:${LD_LIBRARY_PATH:-}"
dataset_id=feasst_lj_high_beta_mu_v1
data_root="${repo_root}/data/grand_canonical_lj/${dataset_id}"

tags=(bm2p2 bm2p0 bm1p6 bm1p2 bm1p0)
mus=(-3.3 -3.0 -2.4 -1.8 -1.5)
beta_mus=(-2.2 -2.0 -1.6 -1.2 -1.0)

task=${SLURM_ARRAY_TASK_ID:?submit as array 0-19}
state_index=$((task / 4))
chain=$((task % 4))
tag=${tags[state_index]}
mu=${mus[state_index]}
beta_mu=${beta_mus[state_index]}
seed=$((2026092100 + state_index * 10 + chain))

frames=2048
stride=2000
equilibration_trials=4000000
production_trials=$((frames * stride))
run_dir="${data_root}/state_${tag}/test_chain_${chain}"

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
  "dataset_id": "${dataset_id}",
  "state_tag": "${tag}",
  "split": "test",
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
  "requested_frames": ${frames},
  "seed": ${seed},
  "holdout": true
}
EOF

cd "${run_dir}"
"${feasst}" < "${input}" > feasst.stdout 2> feasst.stderr
echo "Completed beta_mu=${beta_mu} chain=${chain} frames=${frames}"
