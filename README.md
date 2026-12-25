# Grand Canonical Generators

Grand Canonical Generators sample systems whose particle counts vary with chemical potential. The recommended factorized model samples the particle count, then generates coordinates at that count. This lets you replace the particle-number model and coordinate generator independently.

[Paper](https://arxiv.org/abs/2610.00683) | [Datasets](https://huggingface.co/datasets/andreasburger/grand-generator) | [Project website](https://burgerandreas.github.io/grand-canonical-generators/)

## Install and check the setup

From the repository root, install the locked dependencies with [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --group dev --python 3.12
uv run --locked python -m pytest -q \
  tests/test_supported_configs.py \
  tests/model/test_particle_number.py \
  tests/integration/test_mfi_golden.py \
  tests/dataset/test_mfi_reference_split.py
```

The smoke test runs on CPU with small models and fixed inputs. It checks preset construction, particle-number probabilities, the MFI forward pass, and reference split selection. It requires no reference data, training, or checkpoints. See [installation options](docs/installation.md) for installing without test dependencies.

## Choose a preset

| Preset | Use it to |
| --- | --- |
| [`ideal_gas_factorized`](configs/experiment/ideal_gas_factorized.yaml) | Check particle counts and spatial uniformity against an analytic reference. |
| [`lj_factorized`](configs/experiment/lj_factorized.yaml) | Model a periodic Lennard–Jones fluid across chemical potentials. |
| [`mfi_factorized`](configs/experiment/mfi_factorized.yaml) | Model methane adsorption in a rigid zeolite. Use the [MFI pressure-held-out split](https://huggingface.co/datasets/andreasburger/grand-generator/blob/iclr-release/mfi_methane/pressure_heldout_v2_frames.csv). |

Start with the explicit-factorial particle-number head and raw model samples. Joint GCG and [Morph](https://github.com/maltefranke/morph-chem) are included for comparison, with optional reweighting and correction in [`scripts/evaluation/`](scripts/evaluation/). Presets configure new runs; see the paper for figure-specific settings.

Inspect a preset before running an experiment:

```sh
export PROJECT_ROOT="$PWD"
uv run --locked python run.py experiment=ideal_gas_factorized --cfg job
```

The [dataset card](https://huggingface.co/datasets/andreasburger/grand-generator/tree/iclr-release) describes the reference files, split conventions, and download commands. Use [`scripts/datagen/`](scripts/datagen/) to prepare data for the selected preset.

## Extend the project

- **Add a system.** Start from a [system configuration](configs/system/) and set the dataset, coordinate units, periodic box, and chemical-potential convention. Match those conventions when adding a reference energy or evaluation metric.
- **Swap the particle-number model.** Choose a [particle-number preset](configs/particle_number/) or implement a head alongside [`particle_number.py`](src/grand_canonical_generator/model/particle_number.py). The default head takes dimensionless `beta_mu` and applies the linear chemical-potential term and the factorial term analytically. Set the supported count range for your system, including zero.
- **Swap the coordinate model.** Choose a [model configuration](configs/model/) and [backbone](src/grand_canonical_generator/model/backbones/). The [flow-matching package](src/grand_canonical_generator/flow_matching/) contains interpolation and integration. Keep the coordinate prediction parameterization aligned with the integrator.

See the [configuration guide](configs/README.md) for the available heads, schedules, and experiment settings.

This project grew out of [Morph](https://github.com/maltefranke/morph-chem).

## Citation

```bibtex
@misc{burger2026grandcanonicalgenerators,
  title         = {Grand Canonical Generators},
  author        = {Burger, Andreas and Franke, Malte and Mucko, Luka and
                   Jorner, Kjell and Aspuru-Guzik, Al{\'a}n},
  year          = {2026},
  eprint        = {2610.00683},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2610.00683}
}
```
