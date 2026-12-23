#!/usr/bin/env bash
# Configure CUDA library paths for the selected Python environment.
#
# Usage:
#   source setup_cuda.sh   # under Slurm, also redirects caches off Lustre

# This file is sourced into interactive shells; do not change caller shell options
# (e.g. `set -u`) because that can break tab completion and normal shell usage.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Please source this script, do not execute it:" >&2
  echo "  source setup_cuda.sh" >&2
  exit 1
fi

GRAND_CANONICAL_GENERATOR_SETUP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${GRAND_CANONICAL_GENERATOR_SETUP_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${GRAND_CANONICAL_GENERATOR_SETUP_DIR}/.env"
  set +a
fi

# Under Slurm, keep bytecode/caches/temp off Lustre using configured scratch.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  # shellcheck source=scripts/slurm/node_local.sh
  source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scripts/slurm/node_local.sh"
fi

# Use the selected environment, or the checkout's default environment.
GCG_CUDA_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${VIRTUAL_ENV:-${GRAND_CANONICAL_GENERATOR_SETUP_DIR}/.venv}}"
if [[ "$GCG_CUDA_ENVIRONMENT" != /* ]]; then
  GCG_CUDA_ENVIRONMENT="${GRAND_CANONICAL_GENERATOR_SETUP_DIR}/${GCG_CUDA_ENVIRONMENT}"
fi
NVPKG=""
for GCG_NVIDIA_CANDIDATE in "$GCG_CUDA_ENVIRONMENT"/lib/python*/site-packages/nvidia; do
  if [[ -d "$GCG_NVIDIA_CANDIDATE" ]]; then
    NVPKG="$GCG_NVIDIA_CANDIDATE"
    break
  fi
done
if [[ -z "$NVPKG" ]]; then
  echo "NVIDIA libraries are missing from $GCG_CUDA_ENVIRONMENT." >&2
  echo "Install the locked dependencies: uv sync --locked --group dev" >&2
  return 1
fi
GRAND_CANONICAL_GENERATOR_CUDA_LIBRARY_PATH=""
for GCG_CUDA_LIBRARY_DIR in "$NVPKG"/*/lib; do
  if [[ -d "$GCG_CUDA_LIBRARY_DIR" ]]; then
    GRAND_CANONICAL_GENERATOR_CUDA_LIBRARY_PATH="${GRAND_CANONICAL_GENERATOR_CUDA_LIBRARY_PATH:+${GRAND_CANONICAL_GENERATOR_CUDA_LIBRARY_PATH}:}${GCG_CUDA_LIBRARY_DIR}"
  fi
done

case ":${LD_LIBRARY_PATH:-}:" in
  *":$NVPKG/cusolver/lib:"*) ;;
  *) export LD_LIBRARY_PATH="$GRAND_CANONICAL_GENERATOR_CUDA_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
case ":${LIBRARY_PATH:-}:" in
  *":$NVPKG/cusolver/lib:"*) ;;
  *) export LIBRARY_PATH="$GRAND_CANONICAL_GENERATOR_CUDA_LIBRARY_PATH${LIBRARY_PATH:+:$LIBRARY_PATH}" ;;
esac

# ctypes.util.find_library('cusolver') can be unreliable on cluster nodes;
# preloading it makes resolution deterministic when this wheel is present.
if [[ -f "$NVPKG/cusolver/lib/libcusolver.so.11" ]]; then
  case ":${LD_PRELOAD:-}:" in
    *":$NVPKG/cusolver/lib/libcusolver.so.11:"*) ;;
    *) export LD_PRELOAD="$NVPKG/cusolver/lib/libcusolver.so.11${LD_PRELOAD:+:$LD_PRELOAD}" ;;
  esac
fi

echo "Configured CUDA library paths from:"
echo "  $NVPKG"
