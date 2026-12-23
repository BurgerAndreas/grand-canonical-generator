"""Load optional repository environment settings."""

from __future__ import annotations

import os
from pathlib import Path


def load_repo_env(repo: Path | None = None) -> None:
    """Load values from ``.env`` without replacing existing environment values."""
    root = repo or Path(__file__).resolve().parents[3]
    env_file = root / ".env"
    if env_file.exists():
        for raw in env_file.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            line = line.removeprefix("export ")
            key, separator, value = line.partition("=")
            key = key.strip()
            if not separator or not key or key in os.environ:
                continue
            os.environ[key] = os.path.expandvars(value.strip().strip('"').strip("'"))
    os.environ.setdefault("PROJECT_ROOT", str(root))
