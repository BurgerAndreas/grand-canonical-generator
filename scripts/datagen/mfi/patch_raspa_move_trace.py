#!/usr/bin/env python3
"""Inject optional per-attempt trajectory output into a RASPA2 source copy."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INSTRUMENTATION = (
    ROOT / "scripts" / "datagen" / "mfi" / "raspa_move_trace.c.inc"
)


def replace_once(text: str, old: str, new: str, description: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"expected one {description} insertion point, found {count}"
        )
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--instrumentation",
        type=Path,
        default=DEFAULT_INSTRUMENTATION,
    )
    args = parser.parse_args()

    source = args.source_root / "src" / "monte_carlo.c"
    text = source.read_text()
    marker = "Optional per-attempt trajectory instrumentation for RASPA2"
    if marker in text:
        print(f"already patched: {source}")
        return

    instrumentation = args.instrumentation.read_text().strip()
    text = replace_once(
        text,
        '#include "ewald.h"\n',
        '#include "ewald.h"\n\n' + instrumentation + "\n",
        "instrumentation",
    )
    text = replace_once(
        text,
        "    SimulationStage=PRODUCTION;\n"
        "    for(CurrentCycle=0;CurrentCycle<NumberOfCycles;CurrentCycle++)",
        "    SimulationStage=PRODUCTION;\n"
        "    MoveTraceInitialize();\n"
        "    for(CurrentCycle=0;CurrentCycle<NumberOfCycles;CurrentCycle++)",
        "initialization",
    )

    production_marker = (
        "        // loop over the MC 'steps' per MC 'cycle' "
        "(21 for alchemical)"
    )
    start = text.index(production_marker)
    prefix, production = text[:start], text[start:]
    production = replace_once(
        production,
        "          CurrentComponent=(int)(RandomNumber()*(REAL)NumberOfComponents);\n"
        "\n"
        "          // sample Lambda-histogram",
        "          CurrentComponent=(int)(RandomNumber()*(REAL)NumberOfComponents);\n"
        "\n"
        "          MoveTraceBeforeAttempt(CurrentCycle,j);\n"
        "\n"
        "          // sample Lambda-histogram",
        "before-attempt hook",
    )
    production = replace_once(
        production,
        "          #ifdef DEBUG\n"
        "            DebugEnergyStatus();\n"
        "          #endif\n"
        "        }\n"
        "      }\n"
        "\n"
        "      if(CurrentCycle%OptimizeAcceptenceEvery==0)",
        "          #ifdef DEBUG\n"
        "            DebugEnergyStatus();\n"
        "          #endif\n"
        "\n"
        "          MoveTraceAfterAttempt(CurrentCycle,j);\n"
        "        }\n"
        "      }\n"
        "\n"
        "      if(CurrentCycle%OptimizeAcceptenceEvery==0)",
        "after-attempt hook",
    )
    production = replace_once(
        production,
        "    SimulationStage=FINISHED;",
        "    MoveTraceFinalize();\n"
        "    SimulationStage=FINISHED;",
        "finalization",
    )
    source.write_text(prefix + production)
    print(f"patched {source}")


if __name__ == "__main__":
    main()
