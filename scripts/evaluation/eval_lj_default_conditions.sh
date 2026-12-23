#!/usr/bin/env bash
# Evaluate one trained and one unseen LJ chemical potential.

set -euo pipefail

checkpoint=${1:?checkpoint path is required}
defaults_name=${2:?Hydra defaults name is required}
output_root=${3:?output directory is required}

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
training_root="${GRAND_CANONICAL_GENERATOR_LJ_REFERENCE_ROOT:-${repo_root}/data/grand_canonical_lj/materialized/lj_feasst_mu_grid_v1}"
interpolation_root="${GRAND_CANONICAL_GENERATOR_LJ_INTERPOLATION_REFERENCE_ROOT:-${repo_root}/data/grand_canonical_lj/materialized/lj_feasst_mu_interp_v1}"
reference_split="${GRAND_CANONICAL_GENERATOR_LJ_REFERENCE_SPLIT:-val}"

reference_archives=(
  "${training_root}/state_m4p125/${reference_split}.pt"
  "${interpolation_root}/state_m5p25/${reference_split}.pt"
)
output_names=(
  evaluation.json
  evaluation_beta_mu_m3p5.json
)

mkdir -p "${output_root}"
for index in "${!reference_archives[@]}"; do
  reference_archive="${reference_archives[index]}"
  test -f "${reference_archive}"
  uv run --no-sync python scripts/evaluation/eval_lj.py \
    --checkpoint "${checkpoint}" \
    --experiment "${defaults_name}" \
    --output "${output_root}/${output_names[index]}" \
    --reference-archive "${reference_archive}" \
    --n-graphs 1024 \
    --sampling regular \
    --solver euler \
    --steps 200
done
