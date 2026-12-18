"""Run from a source checkout without an editable installation."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from kautham_studio.cli import main

    raise SystemExit(main())
