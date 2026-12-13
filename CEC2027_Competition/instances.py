"""Fixed competition problem definitions, realization schedule, and official seeds.

PROTECTED FILE. Do not modify it.

This module locks the 20-problem ``Benchmark_S20`` suite (P01–P20) from
``manifests/s20.csv`` with 31 matched Type 1 (``center_beta``) realizations per
problem and a budget of 1,000,000 function evaluations per run. The realization
base seed (42) and algorithm seed sequence (42..72) match PORTAL Studio's
Experiment workspace (Type 1, Manual seed 42), so GUI and CLI runs evaluate
the exact same realizations.

Organizer note (before releasing the competition):
    To use the larger 50-problem suite instead of S20, change ``SUITE_NAME = "S20"``
    below to ``"S50"`` and regenerate ``protected.sha256`` via::

        python -m CEC2027_Competition.verify --write-manifest
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# ── Suite selection (locked before release via protected.sha256) ──────────────
SUITE_NAME: str = "S20"  # "S20" (20 balanced recipes) or "S50" (50 curated recipes)
_SUITE_MANIFESTS: dict[str, str] = {
    "S50": "manifests/s50.csv",
    "S20": "manifests/s20.csv",
}
if SUITE_NAME not in _SUITE_MANIFESTS:
    raise ValueError(f"Unsupported SUITE_NAME={SUITE_NAME!r}; choose from {sorted(_SUITE_MANIFESTS)}.")

SUITE_MANIFEST_PATH: Path = REPO_ROOT / _SUITE_MANIFESTS[SUITE_NAME]

# ── Fixed experimental protocol ───────────────────────────────────────────────
DIMENSION: int = 30
MAX_FE: int = 1_000_000           # 1,000,000 function evaluations per run
RUN_NUMBER: int = 31              # 31 matched Type 1 realizations per problem
ACCEPTED_ERROR: float = 1e-8      # Success threshold: f_best - f_opt <= 1e-8

REALIZATION_TYPE: str = "type1"   # Type 1 (center_beta) realizations
REALIZATION_BASE_SEED: int = 42   # Matches PORTAL Studio's fixed realization base seed
EVALUATION_DEVICE: str = "numpy"  # Deterministic CPU NumPy evaluation

# Anytime evaluation checkpoints across the 1,000,000 FE budget
# (30k–300k match PORTAL Studio's performance_checkpoints; 1M matches final_error)
CHECKPOINTS: tuple[int, ...] = (30_000, 50_000, 100_000, 200_000, 300_000, 1_000_000)
TREND_STEP: int = 10_000          # Trend curve recording stride (100 points per run)

# Fixed per-run sample IDs (1..31) and algorithm RNG seeds (42..72, matching Studio Manual seed 42)
REALIZATION_SAMPLE_IDS: tuple[int, ...] = tuple(range(1, RUN_NUMBER + 1))
ALGORITHM_SEEDS: tuple[int, ...] = tuple(42 + i for i in range(RUN_NUMBER))


@dataclass(frozen=True)
class InstanceSpec:
    """Immutable specification of one CEC 2027 competition problem."""

    name: str            # Competition ID: P01, P02, ...
    recipe_id: str       # Canonical PORTAL recipe ID, e.g. f01_r007
    family: str          # Structural family: Family1 .. Family4
    rel_path: str        # Repository-relative path to the JSON recipe
    dimension: int = DIMENSION
    max_fe: int = MAX_FE
    realization_type: str = REALIZATION_TYPE
    realization_base_seed: int = REALIZATION_BASE_SEED

    @property
    def json_path(self) -> Path:
        return REPO_ROOT / self.rel_path


def _load_instances() -> dict[str, InstanceSpec]:
    if not SUITE_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing suite manifest: {SUITE_MANIFEST_PATH}")
    specs: dict[str, InstanceSpec] = {}
    with SUITE_MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader, start=1):
            label = f"P{index:02d}"
            specs[label] = InstanceSpec(
                name=label,
                recipe_id=row["recipe_id"].strip(),
                family=row["family"].strip(),
                rel_path=row["path"].strip().replace("\\", "/"),
            )
    if not specs:
        raise ValueError(f"Suite manifest {SUITE_MANIFEST_PATH} contains no recipes.")
    return specs


INSTANCES: dict[str, InstanceSpec] = _load_instances()
