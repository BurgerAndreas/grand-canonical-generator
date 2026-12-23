#!/usr/bin/env bash
# Generate and materialize an unseen LJ reference at beta*mu=-3.50.

#SBATCH --job-name=lj_mu_interp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm_logs/slurm_lj_mu_interp_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_lj_mu_interp_%j.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
repo_root="$(cd -- "${repo_root}" && pwd)"
export GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT="${GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT:?set GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT in .env}"
# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/node_local.sh"

feasst_root="${repo_root}/data/software/feasst-0.25.19"
feasst="${feasst_root}/build/bin/feasst"
particle_file="${feasst_root}/particle/lj_new.txt"
export LD_LIBRARY_PATH="${feasst_root}/build/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
dataset_id=lj_feasst_mu_interp_v1
data_root="${repo_root}/data/grand_canonical_lj/${dataset_id}"
run_dir="${data_root}/state_m5p25/val_chain_0"

mu=-5.25
beta_mu=-3.50
num_frames=4096
stride=5000
equilibration_trials=2000000
production_trials=$((num_frames * stride))
seed=2026090800

test -x "${feasst}"
test -f "${particle_file}"
mkdir -p "${run_dir}"

cat >"${data_root}/protocol.json" <<EOF
{
  "protocol_version": "lj-feasst-mu-interp-v1",
  "dataset_id": "${dataset_id}",
  "states": [
    {
      "tag": "m5p25",
      "chemical_potential_reduced": ${mu},
      "beta_chemical_potential": ${beta_mu}
    }
  ],
  "splits": {
    "val": {
      "chain_ids": [0]
    }
  }
}
EOF

cat >"${run_dir}/input.txt" <<EOF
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
  "state_tag": "m5p25",
  "split": "val",
  "chain": 0,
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
"${feasst}" <input.txt >feasst.stdout 2>feasst.stderr

cd "${repo_root}"
export PROJECT_ROOT="${repo_root}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
uv run --no-sync python scripts/datagen/lj/materialize_lj_feasst_mu_grid.py \
  --dataset-id "${dataset_id}" \
  --splits val \
  --states m5p25 \
  --max-particles 160

echo "Reference archive: data/grand_canonical_lj/materialized/${dataset_id}/state_m5p25/val.pt"
