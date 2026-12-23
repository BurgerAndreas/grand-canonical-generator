# Code provenance and third-party notices

Grand Canonical Generators grew out of Morph, developed by Malte Franke and collaborators.

| Component | Source | Terms |
| --- | --- | --- |
| Diffusion Transformer backbone | [DiT](https://github.com/facebookresearch/DiT) and [All-Atom Diffusion Transformers](https://github.com/facebookresearch/all-atom-diffusion-transformer), Meta Platforms, Inc. and affiliates | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Muon optimizer | [Muon](https://github.com/KellerJordan/Muon), Keller Jordan | [MIT](licenses/muon-mit.txt) |

The GCG backbone adapts the transformer to particle configurations and adds conditioning on time, particle count, and system features. The Muon implementation includes changes to batching and orthogonalization settings.

The [Hugging Face dataset](https://huggingface.co/datasets/andreasburger/grand-generator) has its own license.
