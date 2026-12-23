#!/usr/bin/env bash
# Shared Grand-Canonical Generator training body. Sourced by submit_train.sh.
#
# Positional arguments are Hydra overrides. An ``experiment=...`` override is
# required. Hydra settings must never be supplied through environment variables.
#
# Optional operational env:
#   RUN_NAME, RUN_ID, TASK_GROUP
#   EVAL_CMD          optional post-train command; sees $CHECKPOINT.
#   AUTO_EVAL         set to 1 to run the standard evaluator after training.
#   CHAIN_REMAINING   maximum walltime requeues of this Slurm job (empty = unlimited)

set -euo pipefail

: "${SLURM_JOB_ID:?must run under Slurm}"

repo_root="${repo_root:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/common.sh"
init_job

export MASTER_ADDR=127.0.0.1
export WORLD_SIZE=1
export RANK=0
export LOCAL_RANK=0
export MASTER_PORT="${MASTER_PORT:-$((25000 + SLURM_JOB_ID % 5000))}"

hydra_args=()
for arg in "$@"; do
  [[ "${arg}" == "--" ]] || hydra_args+=("${arg}")
done

last_hydra_value() {
  local key=$1 token value=""
  for token in "${hydra_args[@]}"; do
    case "${token}" in
      "${key}="*) value="${token#${key}=}" ;;
      "+${key}="*) value="${token#+${key}=}" ;;
    esac
  done
  printf '%s' "${value}"
}

experiment_name="$(last_hydra_value experiment)"
total_steps="$(last_hydra_value trainer.trainer.max_steps)"
if [[ -z "${experiment_name}" ]]; then
  echo "An experiment=<name> Hydra override is required." >&2
  return 2 2>/dev/null || exit 2
fi
seed="$(last_hydra_value seed)"
seed="${seed:-0}"
batch_size="$(last_hydra_value data.datamodule.batch_size.train)"
muon_lr="$(last_hydra_value model.module.optimizer_config.optimizer.lr)"
train_recipe="$(last_hydra_value train_recipe)"
train_recipe="${train_recipe:-<config default>}"
chain_remaining="${CHAIN_REMAINING:-}"
run_name="${RUN_NAME:-${experiment_name}}"

array_job_id="${SLURM_ARRAY_JOB_ID:-}"
task_id="${SLURM_ARRAY_TASK_ID:-}"
if [[ -n "${RUN_ID:-}" ]]; then
  run_id="${RUN_ID}"
elif [[ -n "${batch_size}" && -n "${array_job_id}" && -n "${task_id}" ]]; then
  run_id="${run_name}_b${batch_size}_s${seed}_${array_job_id}_${task_id}"
elif [[ -n "${batch_size}" ]]; then
  run_id="${run_name}_b${batch_size}_s${seed}_${SLURM_JOB_ID}"
elif [[ -n "${array_job_id}" && -n "${task_id}" ]]; then
  run_id="${run_name}_s${seed}_${array_job_id}_${task_id}"
else
  run_id="${run_name}_s${seed}_${SLURM_JOB_ID}"
fi

export GRAND_CANONICAL_GENERATOR_RUN_ID="${run_id}"
export WANDB_RUN_ID="${run_id}"

if [[ -z "${GRAND_CANONICAL_GENERATOR_SYSTEM:-}" ]]; then
  case "${experiment_name}" in
    ideal_gas_*) GRAND_CANONICAL_GENERATOR_SYSTEM=ideal_gas ;;
    mfi_*) GRAND_CANONICAL_GENERATOR_SYSTEM=mfi_methane ;;
    lj_*) GRAND_CANONICAL_GENERATOR_SYSTEM=lj ;;
    *)
      echo "Set GRAND_CANONICAL_GENERATOR_SYSTEM for experiment=${experiment_name}." >&2
      return 2 2>/dev/null || exit 2
      ;;
  esac
fi
export GRAND_CANONICAL_GENERATOR_SYSTEM
export GRAND_CANONICAL_GENERATOR_TASK_TYPE="${GRAND_CANONICAL_GENERATOR_TASK_TYPE:-training}"
task_root="${GRAND_CANONICAL_GENERATOR_RUN_ROOT}/${GRAND_CANONICAL_GENERATOR_SYSTEM}/${GRAND_CANONICAL_GENERATOR_TASK_TYPE}/${run_id}"
mkdir -p "${task_root}" "${repo_root}/outputs"
complete_marker="${task_root}/complete"

if [[ -f "${complete_marker}" ]]; then
  exit 0
fi
printf '%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SLURM_JOB_ID}" "${chain_remaining}" "${SLURM_RESTART_COUNT:-0}" >>"${task_root}/jobs.tsv"

{
  echo "experiment=${experiment_name}"
  echo "train_recipe=${train_recipe}"
  echo "run_id=${run_id}"
  echo "seed=${seed}"
  echo "total_steps=${total_steps:-<config>}"
  echo "batch_size=${batch_size:-<config default>}"
  echo "muon_lr=${muon_lr:-<config default>}"
  echo "hydra_overrides=${hydra_args[*]}"
} | tee "${task_root}/protocol.txt"

if [[ "${AUTO_EVAL:-0}" == "1" && -z "${EVAL_CMD:-}" ]]; then
  eval_output="${task_root}/evaluation.json"
  case "${experiment_name}" in
    ideal_gas_*)
      EVAL_CMD="uv run --no-sync python scripts/evaluation/eval_ideal_gas.py \
        --checkpoint \"\${CHECKPOINT}\" \
        --experiment \"${experiment_name}\" \
        --output \"${eval_output}\""
      ;;
    mfi_*)
      EVAL_CMD="uv run --no-sync python scripts/evaluation/eval_mfi_methane.py \
        --checkpoint \"\${CHECKPOINT}\" \
        --output \"${eval_output}\""
      ;;
    lj_*)
      EVAL_CMD="bash scripts/evaluation/eval_lj_default_conditions.sh \
        \"\${CHECKPOINT}\" \
        \"${experiment_name}\" \
        \"${task_root}\""
      ;;
    *)
      echo "AUTO_EVAL does not support experiment=${experiment_name}." >&2
      exit 2
      ;;
  esac
fi

GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VAR=CHAIN_REMAINING
GRAND_CANONICAL_GENERATOR_RESUME_CHAIN_VALUE="${chain_remaining}"

# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/grand_canonical_generator_resume.sh"
grand_canonical_generator_resume_install

checkpoint="$(grand_canonical_generator_resume_latest_checkpoint \
  "${GRAND_CANONICAL_GENERATOR_RUN_ROOT}" "${run_id}" \
  step_checkpoints every_n_epochs)"
resume_args=()
[[ -n "${checkpoint}" ]] && resume_args+=("trainer.checkpoint_path='${checkpoint}'" "trainer.weights_path=null")

grand_canonical_generator_resume_run_training "${task_root}/train_${SLURM_JOB_ID}.log" \
  uv run --no-sync python run.py \
  "${hydra_args[@]}" \
  "${resume_args[@]}"

checkpoint="$(grand_canonical_generator_resume_latest_checkpoint \
  "${GRAND_CANONICAL_GENERATOR_RUN_ROOT}" "${run_id}" \
  step_checkpoints every_n_epochs)"
test -n "${checkpoint}" && test -f "${checkpoint}"
if [[ "${total_steps}" =~ ^[1-9][0-9]*$ ]]; then
  grand_canonical_generator_resume_assert_checkpoint_step "${checkpoint}" "${total_steps}"
fi
printf '%s\n' "${checkpoint}" >"${task_root}/checkpoint.txt"
export CHECKPOINT="${checkpoint}"

grand_canonical_generator_resume_assert_not_interrupted
trap - USR1
touch "${complete_marker}"

if [[ -n "${EVAL_CMD:-}" ]]; then
  echo "=== eval ==="
  # Intentional: EVAL_CMD is operator-supplied and may reference $CHECKPOINT.
  # shellcheck disable=SC2086
  eval ${EVAL_CMD} >"${task_root}/eval_${SLURM_JOB_ID}.log" 2>&1
fi

echo "Completed ${run_id}"
