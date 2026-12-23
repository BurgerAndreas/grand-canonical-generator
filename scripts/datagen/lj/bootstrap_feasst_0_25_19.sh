#!/usr/bin/env bash
# Build the pinned FEASST executable on CPU-local scratch and install only the
# runtime files needed by the LJ collection scripts into the repository.

#SBATCH --job-name=build_feasst_02519
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm_logs/slurm_build_feasst_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_build_feasst_%j.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
install_root="${repo_root}/data/software/feasst-0.25.19"

if [[ -x "${install_root}/build/bin/feasst" \
      && -f "${install_root}/build/lib/libfeasstpatch.so" \
      && -f "${install_root}/particle/lj_new.txt" ]]; then
  echo "FEASST 0.25.19 runtime is already installed"
  exit 0
fi

scratch_dir="$(mktemp -d "${GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT:?set GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT in .env}/feasst-0.25.19-${SLURM_JOB_ID}-XXXXXX")"
cleanup() {
  case "${scratch_dir}" in
    "${GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT}"/feasst-0.25.19-${SLURM_JOB_ID}-*) rm -rf -- "${scratch_dir}" ;;
    *) echo "Refusing to remove unexpected scratch path: ${scratch_dir}" >&2 ;;
  esac
}
trap cleanup EXIT

archive="${scratch_dir}/v0.25.19.tar.gz"
curl --fail --location --retry 3 \
  --output "${archive}" \
  https://github.com/usnistgov/feasst/archive/refs/tags/v0.25.19.tar.gz
sha256sum "${archive}"
tar -xzf "${archive}" -C "${scratch_dir}"

source_root="${scratch_dir}/feasst-0.25.19"
build_root="${scratch_dir}/build"
export UV_CACHE_DIR="${scratch_dir}/uv-cache"
uv venv "${scratch_dir}/cmake-venv"
uv pip install --python "${scratch_dir}/cmake-venv/bin/python" "cmake>=3.15,<4"
cmake_bin="${scratch_dir}/cmake-venv/bin/cmake"

"${cmake_bin}" -S "${source_root}" -B "${build_root}" \
  -DUSE_PIP=OFF \
  -DUSE_OPENMP=OFF
"${cmake_bin}" --build "${build_root}" --parallel "${SLURM_CPUS_PER_TASK}"

mkdir -p "${install_root}/build/bin" "${install_root}/build/lib" "${install_root}/particle"
install -m 0755 "${build_root}/bin/feasst" "${install_root}/build/bin/feasst"
install -m 0644 "${build_root}"/libfeasst*.so "${install_root}/build/lib/"
install -m 0644 "${source_root}/particle/lj_new.txt" "${install_root}/particle/lj_new.txt"

LD_LIBRARY_PATH="${install_root}/build/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${install_root}/build/bin/feasst" <<<"MonteCarlo"
echo "Installed FEASST 0.25.19 runtime under ${install_root}"
