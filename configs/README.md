# Configurations

`default.yaml` selects `experiment=mfi_factorized`.
The presets select the model family, system, and training settings.

- `mfi_factorized`: Framework-conditioned MFI model with a factorial particle-number head.
- `lj_factorized`, `lj_factorized_unconstrained`, `lj_joint`, and `lj_morph`: LJ comparisons.
- `lj_factorized_ideal_gas_reference`: the separate recorded LJ ideal-gas-reference MLP ablation.
- `ideal_gas_factorized`, `ideal_gas_joint`, and `ideal_gas_morph`: appendix experiments.

## Particle-number models

All separate particle-number models use MLPs.
Let `s = beta_mu`, `v = reference_log_volume`, and `f` and `g` denote MLPs.
The probability is the softmax of the logits over the finite particle-number support.

| `particle_number=` | Logits for N | Role |
|---|---|---|
| `mlp_factorial` | `f(N) + s*N - log(N!)` | Default; explicit-factorial paper model |
| `mlp_ideal_gas_reference` | `f(N) + N*v + s*N - log(N!)` | Separate single-particle-reference paper ablation |
| `mlp_no_factorial` | `f(N) + s*N` | Additional factorial ablation |
| `mlp_unconstrained` | `g(s)[N]` | Unstructured paper baseline |

The first three MLPs receive N. The unconstrained MLP receives the chemical potential.
The structured MLPs subtract their output at N=0 to fix the additive offset.
Their final layer starts at zero under these presets.
The default and no-factorial presets set `v=0`.

The ideal-gas-reference group requires an explicit `reference_log_volume`.
`experiment=lj_factorized_ideal_gas_reference` supplies the recorded value `5.6154065307 = log(6.5^3)`.
This reference uses physical reduced coordinates, not the normalized model box.
For another system, choose its one-particle reference in the same convention as the chemical potential.
The general reference is q1, as defined in [Equation 17](https://arxiv.org/html/2610.00683v2).
There is no separate one-parameter Poisson model and no particle-number lookup table.

`experiment=lj_factorized_unconstrained` retains its own recorded learning-rate settings.
Changing only `particle_number=mlp_unconstrained` does not select those training settings.
See [Choose a preset](../README.md#choose-a-preset) for the recommended starting configurations.

## Inheritance

`base/core` selects the shared components.
`base/lj_edit_flow` adds LJ data, DiT v2, training, and integration defaults for joint GCG and morph.
It leaves the task selection to each experiment.

| Experiment | Parent | Experiment-specific choices |
|---|---|---|
| `lj_morph` | `base/lj_edit_flow` | Morph task and per-node insertion |
| `lj_joint` | `base/lj_edit_flow` | Joint task, graph-level insertion, and velocity prediction |
| `ideal_gas_morph` | `experiment/lj_morph` | Ideal-gas data, embeddings, and morph task |
| `ideal_gas_joint` | `experiment/lj_joint` | Ideal-gas data, embeddings, and endpoint prediction |
| `ideal_gas_factorized` | `experiment/lj_factorized` | Ideal-gas data, embeddings, and geometry |

Joint GCG and morph inherit the shared base separately.
The ideal-gas experiments reuse the corresponding model family and replace its system settings.
Factorized LJ and MFI experiments select their components directly from `base/core`.
The factorized LJ ablations inherit `experiment/lj_factorized` and override their particle-number model and learning rates.

## Shared settings and tools

The shared groups hold data, model, training, and integration settings.
The factorized presets use 8 layers with width 512 for LJ and 768 for MFI.
The paper uses `schedule=smoothstep`. Available schedules also include `beta`, `cubic`, `fast_power`, and `linear`.
Choose endpoint or velocity prediction to match the integrator.

Development tools remain separate from paper model choices.
`trainer=tuning` enables loss-weight calibration and learning-rate searches.
`train_recipe=lj_offline_step` supplies offline logging and step checkpoint settings.
The portable training tests also use this recipe.
