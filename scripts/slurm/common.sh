#!/usr/bin/env bash
# Shared setup for Grand-Canonical Generator Slurm launchers.
#
# Source this file from a launcher before invoking setup_cuda.sh:
#   source "${repo_root}/scripts/slurm/common.sh"
#   init_job

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Please source this script, do not execute it." >&2
  exit 1
fi

repo_root() {
  if [[ -n "${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-}" ]]; then
    printf '%s\n' "${GRAND_CANONICAL_GENERATOR_REPO_ROOT}"
  else
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd
  fi
}

load_repo_env() {
  local root env_file
  root="$(repo_root)"
  env_file="${root}/.env"
  if [[ -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
  fi
  export GRAND_CANONICAL_GENERATOR_REPO_ROOT="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${root}}"
  export PROJECT_ROOT="${PROJECT_ROOT:-${GRAND_CANONICAL_GENERATOR_REPO_ROOT}}"
}

init_job() {
  local root
  root="$(repo_root)"
  cd -- "${root}"
  load_repo_env

  # shellcheck disable=SC1091
  source "${root}/setup_cuda.sh"

  export GRAND_CANONICAL_GENERATOR_RUN_ROOT="${GRAND_CANONICAL_GENERATOR_RUN_ROOT:-${root}/outputs/results}"
  export WANDB_MODE="${WANDB_MODE:-disabled}"
  export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
  export GRAND_CANONICAL_GENERATOR_COMPILE="${GRAND_CANONICAL_GENERATOR_COMPILE:-0}"
  export GRAND_CANONICAL_GENERATOR_TRUSTED_CONSTRUCT="${GRAND_CANONICAL_GENERATOR_TRUSTED_CONSTRUCT:-1}"
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${OMP_NUM_THREADS}}"
  export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-${GRAND_CANONICAL_GENERATOR_SCRATCH:-/tmp}/uv}"
}

require_file() {
  if [[ ! -f "$1" ]]; then
    printf 'Required file does not exist: %s\n' "$1" >&2
    return 1
  fi
}
