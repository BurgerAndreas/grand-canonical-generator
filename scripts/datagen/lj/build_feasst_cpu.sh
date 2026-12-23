#!/usr/bin/env bash
# Build the pinned FEASST executable on a CPU compute node.

#SBATCH --job-name=build_feasst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm_logs/slurm_build_feasst_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_build_feasst_%j.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
repo_root="$(cd -- "${repo_root}" && pwd)"
feasst_root="${repo_root}/data/software/feasst-0.25.19"
cmake="${repo_root}/data/software/cmake-venv/bin/cmake"

mkdir -p "${feasst_root}/build"
cd "${feasst_root}/build"
"${cmake}" -DUSE_PIP=OFF -DUSE_OPENMP=OFF ..
make install -j "${SLURM_CPUS_PER_TASK}"
"${feasst_root}/build/bin/feasst" <<<"MonteCarlo"
