"""Shared pytest configuration.

Ensures the ``src`` layout is importable even when the package is not
installed (e.g. running bare ``pytest`` instead of ``uv run pytest``).
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
