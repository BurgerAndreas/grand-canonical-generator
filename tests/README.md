# Tests

Start with the [CPU smoke test](../README.md#install-and-check-the-setup). It checks model construction, particle-number probabilities, and the MFI forward pass with fixed inputs.

Run the full CPU suite when changing training, sampling, or checkpoint handling.

```sh
uv run --locked python -m pytest -q tests
```

The integration tests use small ideal-gas models to check optimizer updates, checkpoint reload and resume, and sampling from empty states. They generate their own inputs and checkpoints. The MFI fixture checks framework conditioning against fixed reference predictions.

Check changes to numerical fixtures against an independent reference before updating the expected values.
