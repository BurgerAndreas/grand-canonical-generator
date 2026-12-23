#!/usr/bin/env bash
# Generic Grand-Canonical Generator training launcher.
#
# Hydra presets and command-line overrides define the experiment.
#
# Example:
#   sbatch --partition=<gpu_partition> --time=02:00:00 \
#     scripts/slurm/submit_train.sh -- \
#     experiment=lj_factorized train_recipe=lj_offline_step \
#     trainer.trainer.max_steps=20000 \
#     data.datamodule.batch_size.train=1024 \
#     data.datamodule.batch_size.val=1024 \
#     data.datamodule.batch_size.test=1024
#
# All arguments after the optional `--` are Hydra overrides. Environment
# variables are reserved for operational metadata and must not configure Hydra.

#SBATCH --job-name=morph_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=outputs/slurm_logs/slurm_morph_train_%j.log
#SBATCH --error=outputs/slurm_logs/slurm_morph_train_%j.err

set -euo pipefail
# Slurm may execute a submitted script from its spool copy, making
# BASH_SOURCE point outside the repository. Prefer the submission directory
# (or an explicit override) and only derive from BASH_SOURCE as a fallback.
repo_root="${GRAND_CANONICAL_GENERATOR_REPO_ROOT:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "${repo_root}" ]]; then
  repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
repo_root="$(cd -- "${repo_root}" && pwd)"
# shellcheck disable=SC1091
source "${repo_root}/scripts/slurm/train_job.sh" "$@"
