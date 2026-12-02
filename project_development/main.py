"""Compatibility launcher for the ``neutrions-train`` command."""

import sys
from importlib import import_module
from pathlib import Path

# Support the common ``src``-layout when this file is run from the repository.
_src = Path(__file__).resolve().parent / "src"
if _src.is_dir():
    sys.path.insert(0, str(_src))

main = import_module("neutrions.pipeline").main


if __name__ == "__main__":
    raise SystemExit(main())
