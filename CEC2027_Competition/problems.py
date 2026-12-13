"""Immutable black-box problem wrappers for the CEC 2027 PORTAL competition.

PROTECTED FILE. Do not modify it.

Every competition instance (``P01``, ``P02``, ...) is locked to its recipe JSON,
evaluation budget, and matched Type 1 (``center_beta``) realization schedule. Attempting
to override competition settings raises ``ValueError``.

Algorithms interact ONLY with the black-box attributes and methods exposed by
``CompetitionProblem``:
    - ``problem.d``, ``problem.lb``, ``problem.ub``, ``problem.max_fe``
    - ``problem.fe_count``, ``problem.remaining_fe()``, ``problem.is_done()``
    - ``problem.best_f``, ``problem.best_x``
    - ``problem.evaluate(x)`` and ``problem.evaluate_batch(X)``
    - ``problem.random_solution()`` and ``problem.random_population(n)``

Internal PORTAL parameters (component centers, rotation matrices, optima, and
block structures) are intentionally not exposed.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from portal_core.optimum import global_optimum_value
from portal_problem import PortalProblem
from portal_studio.experiment_runner.normalisation import reference_scale

from CEC2027_Competition.instances import (
    CHECKPOINTS,
    EVALUATION_DEVICE,
    INSTANCES,
    InstanceSpec,
    TREND_STEP,
)


class CompetitionProblem:
    """Black-box wrapper around a realized ``PortalProblem`` with checkpoint logging."""

    def __init__(
        self,
        spec: InstanceSpec,
        sample_id: int,
        *,
        max_fe: int | None = None,
        checkpoints: Sequence[int] | None = None,
        trend_step: int | None = None,
        _allow_smoke_override: bool = False,
    ) -> None:
        if max_fe is not None and max_fe != spec.max_fe and not _allow_smoke_override:
            raise ValueError(
                f"{spec.name} is a fixed CEC 2027 competition problem; max_fe cannot be "
                f"changed from {spec.max_fe} to {max_fe}."
            )
        effective_max_fe = int(spec.max_fe if max_fe is None else max_fe)
        self._spec = spec
        self._sample_id = int(sample_id)

        self._portal = PortalProblem(
            str(spec.json_path),
            max_fe=effective_max_fe,
            record_convergence=False,
            evaluation_device=EVALUATION_DEVICE,
            realization_type=spec.realization_type,
            realization_base_seed=spec.realization_base_seed,
            realization_sample_id=self._sample_id,
        )
        if int(self._portal.d) != spec.dimension:
            raise ValueError(
                f"{spec.name} expected dimension {spec.dimension}, got {self._portal.d}."
            )

        # Analytic optimum and deterministic reference scale (kept private from algorithms)
        self._f_opt: float = float(global_optimum_value(self._portal.instance))
        ref_scale, ref_reason = reference_scale(self._portal.instance)
        self._reference_scale: float | None = float(ref_scale) if ref_scale is not None else None
        self._normalisation_reason: str | None = ref_reason

        # Checkpoint and trend tracking schedules
        raw_checkpoints = CHECKPOINTS if checkpoints is None else tuple(checkpoints)
        self._checkpoints: tuple[int, ...] = tuple(
            sorted({cp for cp in raw_checkpoints if 1 <= cp <= effective_max_fe} | {effective_max_fe})
        )
        self._checkpoint_errors: dict[int, float] = {}

        step = TREND_STEP if trend_step is None else max(1, int(trend_step))
        grid = list(range(step, effective_max_fe + 1, step))
        if not grid or grid[-1] != effective_max_fe:
            grid.append(effective_max_fe)
        self._trend_points: tuple[int, ...] = tuple(grid)
        self._trend_cursor: int = 0
        self._trend_errors: list[tuple[int, float]] = []
        self._convergence: list[tuple[int, float]] = []

    # ── Public black-box interface ────────────────────────────────────────────

    @property
    def d(self) -> int:
        return int(self._portal.d)

    @property
    def lb(self) -> np.ndarray:
        return self._portal.lb.copy()

    @property
    def ub(self) -> np.ndarray:
        return self._portal.ub.copy()

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lb, self.ub

    @property
    def max_fe(self) -> int:
        return int(self._portal.max_fe)

    @property
    def fe_count(self) -> int:
        return int(self._portal.fe_count)

    @property
    def best_f(self) -> float:
        return float(self._portal.best_f)

    @property
    def best_x(self) -> np.ndarray | None:
        return None if self._portal.best_x is None else self._portal.best_x.copy()

    @property
    def convergence(self) -> list[tuple[int, float]]:
        return list(self._convergence)

    def remaining_fe(self) -> int:
        return int(self._portal.remaining_fe())

    def is_done(self) -> bool:
        return bool(self._portal.is_done())

    def random_solution(self) -> np.ndarray:
        return self._portal.random_solution()

    def random_population(self, n: int) -> np.ndarray:
        return self._portal.random_population(n)

    _BOUND_TOL: float = 1e-9

    def evaluate(self, x: np.ndarray) -> float:
        if self._portal.fe_count >= self._portal.max_fe:
            raise RuntimeError(
                f"Budget exhausted: {self._portal.fe_count}/{self._portal.max_fe} FEs used."
            )
        vec = np.asarray(x, dtype=float).reshape(-1)
        if vec.size != self._portal.d:
            raise ValueError(
                f"Solution dimension mismatch. Expected {self._portal.d}, got {vec.size}"
            )
        prev_fe = self._portal.fe_count
        prev_best = self._portal.best_f
        in_bounds = bool(
            np.all(np.isfinite(vec))
            and np.all(vec >= self._portal.lb - self._BOUND_TOL)
            and np.all(vec <= self._portal.ub + self._BOUND_TOL)
        )
        if not in_bounds:
            self._portal.fe_count += 1
            self._record_progress(prev_fe, self._portal.fe_count, np.array([np.inf], dtype=float), prev_best=prev_best)
            return float("inf")

        f = float(self._portal.evaluate(vec))
        if not np.isfinite(f):
            f = float("inf")
        self._record_progress(prev_fe, self._portal.fe_count, np.array([f], dtype=float), prev_best=prev_best)
        return f

    def evaluate_batch(self, x: np.ndarray) -> np.ndarray:
        samples = np.asarray(x, dtype=float)
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        elif samples.ndim == 2 and samples.shape[1] != self._portal.d and samples.shape[0] == self._portal.d:
            samples = samples.reshape(1, -1)
        samples = samples.reshape(samples.shape[0], -1)
        if samples.shape[1] != self._portal.d:
            raise ValueError(
                f"Solution dimension mismatch. Expected {self._portal.d}, got {samples.shape[1]}"
            )
        if self._portal.fe_count >= self._portal.max_fe or samples.shape[0] == 0:
            return np.empty(0, dtype=float)

        count = min(samples.shape[0], self._portal.remaining_fe())
        batch = samples[:count]
        prev_fe = self._portal.fe_count
        prev_best = self._portal.best_f

        valid_mask = (
            np.all(np.isfinite(batch), axis=1)
            & np.all(batch >= self._portal.lb - self._BOUND_TOL, axis=1)
            & np.all(batch <= self._portal.ub + self._BOUND_TOL, axis=1)
        )
        if bool(np.all(valid_mask)):
            values = self._portal.evaluate_batch(batch)
            values = np.where(np.isfinite(values), values, np.inf)
        else:
            values = np.full(count, np.inf, dtype=float)
            valid_count = int(np.sum(valid_mask))
            if valid_count > 0:
                valid_vals = self._portal.evaluate_batch(batch[valid_mask])
                valid_vals = np.where(np.isfinite(valid_vals), valid_vals, np.inf)
                values[valid_mask] = valid_vals
            invalid_count = count - valid_count
            if invalid_count > 0:
                self._portal.fe_count += invalid_count

        if values.size > 0:
            self._record_progress(prev_fe, self._portal.fe_count, values, prev_best=prev_best)
        return values

    def reset(self) -> None:
        raise RuntimeError(
            "CompetitionProblem cannot be reset manually; the competition runner creates "
            "a fresh realization for each official run."
        )

    # ── Internal logging used by CEC2027_Competition.run ──────────────────────

    def _record_progress(
        self,
        prev_fe: int,
        new_fe: int,
        values: np.ndarray,
        *,
        prev_best: float | None = None,
    ) -> None:
        # Compute NaN-safe running best across the evaluated batch so exact checkpoint hits are accurate.
        safe_values = np.where(np.isfinite(values), values, np.inf)
        running_min = np.minimum.accumulate(safe_values)
        if prev_best is not None and np.isfinite(prev_best):
            running_min = np.minimum(running_min, prev_best)

        for cp in self._checkpoints:
            if prev_fe < cp <= new_fe:
                best_at_cp = float(running_min[cp - prev_fe - 1])
                err = abs(best_at_cp - self._f_opt)
                self._checkpoint_errors[cp] = err
                self._convergence.append((cp, best_at_cp))

        while self._trend_cursor < len(self._trend_points):
            tp = self._trend_points[self._trend_cursor]
            if tp > new_fe:
                break
            if tp > prev_fe:
                best_at_tp = float(running_min[tp - prev_fe - 1])
                self._trend_errors.append((tp, abs(best_at_tp - self._f_opt)))
            self._trend_cursor += 1

    def _finalize_metrics(self) -> dict[str, object]:
        """Return runner-only evaluation summary (never called by participant code)."""
        final_error = abs(float(self._portal.best_f) - self._f_opt) if np.isfinite(self._portal.best_f) else float("inf")
        # Fill any unreached checkpoints if an algorithm terminated early.
        checkpoints = {}
        for cp in self._checkpoints:
            checkpoints[cp] = self._checkpoint_errors.get(cp, final_error)
        while self._trend_cursor < len(self._trend_points):
            tp = self._trend_points[self._trend_cursor]
            self._trend_errors.append((tp, final_error))
            self._trend_cursor += 1

        norm_error = (
            final_error / self._reference_scale
            if (self._reference_scale is not None and self._reference_scale > 0 and np.isfinite(final_error))
            else None
        )
        return {
            "fe_used": int(self._portal.fe_count),
            "best_f": float(self._portal.best_f),
            "f_opt": float(self._f_opt),
            "final_error": float(final_error),
            "reference_scale": self._reference_scale,
            "normalised_error": norm_error,
            "normalisation_reason": self._normalisation_reason,
            "checkpoints": checkpoints,
            "trend": list(self._trend_errors),
        }

    def __repr__(self) -> str:
        return (
            f"CompetitionProblem(d={self.d}, "
            f"max_fe={self.max_fe}, fe_used={self.fe_count}, best_f={self.best_f:.6e})"
        )


def create_problem(
    name: str,
    sample_id: int,
    *,
    max_fe: int | None = None,
    checkpoints: Sequence[int] | None = None,
    trend_step: int | None = None,
    _allow_smoke_override: bool = False,
) -> CompetitionProblem:
    """Instantiate one locked competition problem for a given realization sample ID."""
    if name not in INSTANCES:
        raise KeyError(f"Unknown competition problem {name!r}; expected one of {sorted(INSTANCES)}.")
    return CompetitionProblem(
        INSTANCES[name],
        sample_id=sample_id,
        max_fe=max_fe,
        checkpoints=checkpoints,
        trend_step=trend_step,
        _allow_smoke_override=_allow_smoke_override,
    )
