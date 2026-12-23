#!/usr/bin/env bash
# Generic scientific evaluation launcher.
#
# Usage:
#   sbatch scripts/slurm/submit_eval.sh -- \
#     lj CHECKPOINT DEFAULTS OUTPUT [evaluator arguments]

#SBATCH --job-name=morph_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm_logs/slurm_morph_eval_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_morph_eval_%j.err

set -euo pipefail

repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "${repo_root}" ]]; then
  repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
repo_root="$(cd -- "${repo_root}" && pwd)"

# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/common.sh"
init_job

[[ "${1:-}" == "--" ]] && shift
system=${1:?system is required}
checkpoint=${2:?checkpoint is required}
experiment=${3:?Hydra defaults package is required}
output=${4:?output path is required}
shift 4

case "${system}" in
  ideal_gas)
    evaluator=scripts/evaluation/eval_ideal_gas.py
    uv_args=()
    evaluator_args=(--experiment "${experiment}")
    ;;
  lj)
    evaluator=scripts/evaluation/eval_lj.py
    uv_args=(--with torchdiffeq)
    evaluator_args=(--experiment "${experiment}")
    ;;
  mfi_methane)
    evaluator=scripts/evaluation/eval_mfi_methane.py
    uv_args=()
    evaluator_args=()
    ;;
  *)
    echo "system must be ideal_gas, lj, or mfi_methane" >&2
    exit 2
    ;;
esac

uv run --no-sync "${uv_args[@]}" python "${evaluator}" \
  --checkpoint "${checkpoint}" \
  "${evaluator_args[@]}" \
  --output "${output}" \
  "$@"
