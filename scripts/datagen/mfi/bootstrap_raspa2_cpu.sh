#!/usr/bin/env bash
# Build RASPA2 on a CPU compute node.

#SBATCH --job-name=build_raspa2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/slurm_logs/slurm_build_raspa2_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_build_raspa2_%j.err

set -euo pipefail
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
repo_root="$(cd -- "${repo_root}" && pwd)"
cd "${repo_root}/data/software/RASPA2"

build_log="${TMPDIR:-/tmp}/raspa2-build-${SLURM_JOB_ID:-$$}.log"
if ! (
  make clean &&
    ./configure --prefix="${repo_root}/data/software/raspa2-install" &&
    make -j4 &&
    make install
) >"${build_log}" 2>&1; then
  cat "${build_log}" >&2
  exit 1
fi
rm -f "${build_log}"

simulate="${repo_root}/data/software/raspa2-install/bin/simulate"
if [[ ! -x "${simulate}" ]]; then
  echo "RASPA build did not create executable: ${simulate}" >&2
  exit 1
fi
