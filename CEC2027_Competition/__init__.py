"""CEC 2027 Competition on Continuous Single-Objective Black-Box Optimization (PORTAL).

This package sits at the root of the PORTAL repository and provides:
  - Fixed, immutable competition problems loaded from the selected PORTAL suite
    with matched Type 1 (``center_beta``) realizations and locked official seeds.
  - SHA-256 integrity verification of all protected platform, recipe, and runner files.
  - A parallel competition runner that writes standardized SQLite result bundles
    (``summary.sqlite`` and ``trend.sqlite``).
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
