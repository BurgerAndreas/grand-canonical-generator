# Installation

Install the locked dependencies and test tools with Python 3.12.

```sh
uv sync --locked --group dev --python 3.12
```

For an environment without test tools, pass `--no-dev`.

```sh
uv sync --locked --no-dev --python 3.12
```

`uv` creates `.venv` and installs the versions in `uv.lock`. Run commands with `uv run --locked`. The [CPU smoke test](../README.md#install-and-check-the-setup) checks the installation using small models and fixed inputs.
