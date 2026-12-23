#!/usr/bin/env bash
# Shared Slurm walltime/resume lifecycle for Grand-Canonical Generator training jobs.
#
# Source this file from an sbatch script after setting:
#   GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VAR    environment variable holding the optional limit
#   GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VALUE  empty for unlimited restarts, otherwise N
#   GRAND_CANONICAL_GENERATOR_RESUME_REQUEUE_DEADLINE  seconds after USR1 before a forced
#                                                  requeue (default 270; keep below the
#                                                  --signal=B:USR1@<seconds> margin)
#
# Lightning owns checkpoint serialization.  On Slurm's batch-shell USR1, this
# helper forwards USR1 to the training process; the signal-aware Lightning
# ModelCheckpoint then saves after the current batch.  When training exits,
# the helper requeues the same Slurm job, so continuations keep the job ID and
# SLURM_RESTART_COUNT counts the restarts.  Slurm reuses the batch script and
# environment of the original submission.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "scripts/slurm/grand_canonical_generator_resume.sh must be sourced by an sbatch script." >&2
  exit 2
fi

grand_canonical_generator_resume_checkpoint_complete() {
  "${repo_root}/.venv/bin/python" -c 'import sys, zipfile; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)' "$1"
}

grand_canonical_generator_resume_latest_checkpoint() {
  local run_root=$1 run_id=$2 checkpoint="" candidate leaf
  local checkpoint_step=-1 candidate_name candidate_step
  shift 2
  shopt -s nullglob
  for leaf in "$@"; do
    for candidate in "${run_root}"/*/*/"${run_id}"/"${leaf}"/*.ckpt; do
      if ! grand_canonical_generator_resume_checkpoint_complete "${candidate}"; then
        echo "Skipping incomplete checkpoint: ${candidate}" >&2
        continue
      fi
      candidate_name="$(basename "${candidate}")"
      candidate_step=-1
      [[ "${candidate_name}" =~ step=([0-9]+)\.ckpt$ ]] && candidate_step="${BASH_REMATCH[1]}"
      if (( candidate_step > checkpoint_step )) || {
        (( candidate_step == checkpoint_step )) &&
          [[ -n "${checkpoint}" && "${candidate}" -nt "${checkpoint}" ]]
      }; then
        checkpoint="${candidate}"
        checkpoint_step="${candidate_step}"
      fi
    done
    for candidate in "${run_root}"/*/20??-??-??/"${run_id}"/"${leaf}"/*.ckpt; do
      if ! grand_canonical_generator_resume_checkpoint_complete "${candidate}"; then
        echo "Skipping incomplete checkpoint: ${candidate}" >&2
        continue
      fi
      candidate_name="$(basename "${candidate}")"
      candidate_step=-1
      [[ "${candidate_name}" =~ step=([0-9]+)\.ckpt$ ]] && candidate_step="${BASH_REMATCH[1]}"
      if (( candidate_step > checkpoint_step )) || {
        (( candidate_step == checkpoint_step )) &&
          [[ -n "${checkpoint}" && "${candidate}" -nt "${checkpoint}" ]]
      }; then
        checkpoint="${candidate}"
        checkpoint_step="${candidate_step}"
      fi
    done
  done
  shopt -u nullglob
  printf '%s\n' "${checkpoint}"
}

grand_canonical_generator_resume_assert_checkpoint_step() {
  local checkpoint=$1 expected_step=$2 checkpoint_name checkpoint_step
  checkpoint_name="$(basename "${checkpoint}")"
  if [[ ! "${checkpoint_name}" =~ step=([0-9]+)\.ckpt$ ]]; then
    echo "Cannot verify training completion from checkpoint ${checkpoint_name}." >&2
    return 1
  fi
  checkpoint_step="${BASH_REMATCH[1]}"
  if (( checkpoint_step < expected_step )); then
    echo "Training incomplete: checkpoint step ${checkpoint_step} < requested ${expected_step}." >&2
    return 1
  fi
}

grand_canonical_generator_resume_restart_allowed() {
  local limit="${GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VALUE}"
  [[ -z "${limit}" ]] && return 0
  [[ "${limit}" =~ ^[0-9]+$ ]] || {
    echo "${GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VAR} must be a non-negative integer or empty." >&2
    return 2
  }
  (( ${SLURM_RESTART_COUNT:-0} < limit ))
}

# `scontrol requeue` terminates every process of the current allocation, so
# nothing after a successful call runs.
grand_canonical_generator_resume_requeue() {
  local requeue_id="${SLURM_JOB_ID}"
  if [[ -n "${SLURM_ARRAY_JOB_ID:-}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    requeue_id="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  fi
  if ! grand_canonical_generator_resume_restart_allowed; then
    echo "Restart limit ${GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VALUE} reached; not requeueing ${requeue_id}." >&2
    return 1
  fi
  echo "Requeueing ${requeue_id} as restart $(( ${SLURM_RESTART_COUNT:-0} + 1 ))."
  scontrol requeue "${requeue_id}" || {
    echo "WARNING: failed to requeue ${requeue_id}." >&2
    return 1
  }
}

grand_canonical_generator_resume_on_walltime_signal() {
  (( GRAND_CANONICAL_GENERATOR_RESUME_WALLTIME_SIGNAL )) && return 0
  GRAND_CANONICAL_GENERATOR_RESUME_WALLTIME_SIGNAL=1
  # Slurm kills the job at walltime without requeueing it, so requeue before
  # the deadline even if the checkpoint save has not finished.
  (
    trap - USR1
    sleep "${GRAND_CANONICAL_GENERATOR_RESUME_REQUEUE_DEADLINE}"
    echo "Training did not exit ${GRAND_CANONICAL_GENERATOR_RESUME_REQUEUE_DEADLINE}s after the walltime signal." >&2
    grand_canonical_generator_resume_requeue
  ) &
  GRAND_CANONICAL_GENERATOR_RESUME_DEADLINE_PID=$!
  echo "Received walltime signal; forwarding Lightning checkpoint request."
  if [[ -n "${GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID}" ]] && kill -0 "${GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID}" 2>/dev/null; then
    kill -USR1 "${GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID}" 2>/dev/null || true
    local child_pid
    for child_pid in $(pgrep -P "${GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID}" 2>/dev/null || true); do
      kill -USR1 "${child_pid}" 2>/dev/null || true
    done
  fi
}

grand_canonical_generator_resume_install() {
  : "${GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VAR:?GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VAR is required}"
  : "${GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VALUE:=}"
  : "${GRAND_CANONICAL_GENERATOR_RESUME_REQUEUE_DEADLINE:=270}"
  : "${GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID:=}"
  : "${GRAND_CANONICAL_GENERATOR_RESUME_DEADLINE_PID:=}"
  : "${GRAND_CANONICAL_GENERATOR_RESUME_WALLTIME_SIGNAL:=0}"
  grand_canonical_generator_resume_restart_allowed || (( $? == 1 )) || exit 2
  trap grand_canonical_generator_resume_on_walltime_signal USR1
}

grand_canonical_generator_resume_run_training() {
  local log_path=$1
  shift
  echo "=== job ${SLURM_JOB_ID} restart ${SLURM_RESTART_COUNT:-0} on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >>"${log_path}"
  "$@" >>"${log_path}" 2>&1 &
  GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID=$!

  local status=1
  while true; do
    if wait "${GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID}"; then
      status=0
      break
    else
      status=$?
    fi
    if (( GRAND_CANONICAL_GENERATOR_RESUME_WALLTIME_SIGNAL )) && kill -0 "${GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID}" 2>/dev/null; then
      continue
    fi
    break
  done
  GRAND_CANONICAL_GENERATOR_RESUME_TRAIN_PID=""

  # Requeue after a walltime warning even if training finished in the warning
  # window; the restart then sees the final checkpoint and completes.
  if (( GRAND_CANONICAL_GENERATOR_RESUME_WALLTIME_SIGNAL )); then
    if [[ -n "${GRAND_CANONICAL_GENERATOR_RESUME_DEADLINE_PID}" ]]; then
      kill "${GRAND_CANONICAL_GENERATOR_RESUME_DEADLINE_PID}" 2>/dev/null || true
    fi
    grand_canonical_generator_resume_requeue || true
    return 1
  fi
  return "${status}"
}

grand_canonical_generator_resume_assert_not_interrupted() {
  (( GRAND_CANONICAL_GENERATOR_RESUME_WALLTIME_SIGNAL == 0 ))
}
