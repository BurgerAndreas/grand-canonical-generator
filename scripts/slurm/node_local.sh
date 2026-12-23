#!/usr/bin/env bash
# Redirect caches, temp, bytecode, and databases off Lustre onto node-local disk.
#
# Source from a compute-node job (setup_cuda.sh does this when SLURM_JOB_ID is set):
#   source scripts/slurm/node_local.sh
#   stage_database /path/to/file.db   # copies db + -wal/-shm (or an LMDB dir)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "scripts/slurm/node_local.sh must be sourced." >&2
  exit 2
fi

_scratch_root() {
  if [[ -n "${GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT:-}" &&
    -d "${GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT}" &&
    -w "${GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT}" ]]; then
    printf '%s\n' "${GRAND_CANONICAL_GENERATOR_SCRATCH_ROOT}"
  elif [[ -d /tmp && -w /tmp ]]; then
    printf '%s\n' /tmp
  fi
}

init_node_local() {
  local scratch job user
  scratch="$(_scratch_root)"
  if [[ -z "${scratch}" ]]; then
    echo "WARNING: no writable configured scratch directory or /tmp; caches may land on Lustre." >&2
    return 0
  fi
  job="${SLURM_JOB_ID:-$$}"
  user="${USER:-$(whoami)}"
  export GRAND_CANONICAL_GENERATOR_SCRATCH="${GRAND_CANONICAL_GENERATOR_SCRATCH:-${scratch}/${user}/grand-canonical-generator-${job}}"
  mkdir -p \
    "${GRAND_CANONICAL_GENERATOR_SCRATCH}/tmp" \
    "${GRAND_CANONICAL_GENERATOR_SCRATCH}/uv" \
    "${GRAND_CANONICAL_GENERATOR_SCRATCH}/xdg" \
    "${GRAND_CANONICAL_GENERATOR_SCRATCH}/hf" \
    "${GRAND_CANONICAL_GENERATOR_SCRATCH}/pycache" \
    "${GRAND_CANONICAL_GENERATOR_SCRATCH}/mpl" \
    "${GRAND_CANONICAL_GENERATOR_SCRATCH}/db"
  export TMPDIR="${GRAND_CANONICAL_GENERATOR_SCRATCH}/tmp"
  export TMP="${TMPDIR}"
  export TEMP="${TMPDIR}"
  export UV_CACHE_DIR="${GRAND_CANONICAL_GENERATOR_SCRATCH}/uv"
  export XDG_CACHE_HOME="${GRAND_CANONICAL_GENERATOR_SCRATCH}/xdg"
  export HF_HOME="${GRAND_CANONICAL_GENERATOR_SCRATCH}/hf"
  export MPLCONFIGDIR="${GRAND_CANONICAL_GENERATOR_SCRATCH}/mpl"
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONPYCACHEPREFIX="${GRAND_CANONICAL_GENERATOR_SCRATCH}/pycache"
}

# Copy a SQLite database (file + -wal/-shm sidecars) or an LMDB directory to
# node-local disk. Prints the destination path.
stage_database() {
  local src dest base
  src="${1:?stage_database requires a path}"
  if [[ -z "${GRAND_CANONICAL_GENERATOR_SCRATCH:-}" ]]; then
    init_node_local
  fi
  if [[ -z "${GRAND_CANONICAL_GENERATOR_SCRATCH:-}" ]]; then
    echo "stage_database: GRAND_CANONICAL_GENERATOR_SCRATCH is unset" >&2
    return 1
  fi
  if [[ ! -e "${src}" ]]; then
    echo "stage_database: missing ${src}" >&2
    return 1
  fi
  mkdir -p "${GRAND_CANONICAL_GENERATOR_SCRATCH}/db"
  base="$(basename "${src}")"
  dest="${GRAND_CANONICAL_GENERATOR_SCRATCH}/db/${base}"
  if [[ -d "${src}" ]]; then
    mkdir -p "${dest}"
    cp -a "${src}/." "${dest}/"
  else
    cp -a "${src}" "${dest}"
    # SQLite WAL sidecars: both name-wal and name.db-wal spellings.
    local side
    for side in "${src}-wal" "${src}-shm" "${src}.wal" "${src}.shm"; do
      if [[ -e "${side}" ]]; then
        cp -a "${side}" "${GRAND_CANONICAL_GENERATOR_SCRATCH}/db/$(basename "${side}")"
      fi
    done
  fi
  printf '%s\n' "${dest}"
}

init_node_local
