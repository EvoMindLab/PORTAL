"""Per-step recording subclass of ``PortalProblem``.

Wraps every ``evaluate`` / ``evaluate_batch`` call to append a Frame to a tape
that the Education tab plays back.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from portal_problem import PortalProblem   # noqa: E402


@dataclass
class Frame:
    """One playback frame — particles + fitnesses at one batch evaluation."""
    positions: np.ndarray   # shape (P, d)
    fitnesses: np.ndarray   # shape (P,)
    fe_count: int           # total FEs consumed after this frame
    best_x: Optional[np.ndarray]
    best_f: float


class RecordingProblem(PortalProblem):
    """``PortalProblem`` that records each evaluation as a Frame.

    When ``record_positions=False`` (used by batch experiments that only need
    convergence checkpoints and final error), candidate coordinates and full
    per-evaluation frames are not retained; instead, only the exact
    best-so-far improvement steps (including within-batch improvements) are
    recorded.
    """

    _BOUND_TOL: float = 1e-9

    def __init__(self, *args,
                 progress_callback: Callable[[int, int], None] | None = None,
                 record_positions: bool = True,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.record_positions = bool(record_positions)
        self.tape: List[Frame] = []
        self._history_fe: List[int] = []
        self._history_best_f: List[float] = []
        self._history_best_seen: float = float("inf")
        self._progress_callback = progress_callback

    def _is_in_bounds(self, vec: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(vec))
            and np.all(vec >= self.lb - self._BOUND_TOL)
            and np.all(vec <= self.ub + self._BOUND_TOL)
        )

    def _valid_batch_mask(self, batch: np.ndarray) -> np.ndarray:
        return (
            np.all(np.isfinite(batch), axis=1)
            & np.all(batch >= self.lb - self._BOUND_TOL, axis=1)
            & np.all(batch <= self.ub + self._BOUND_TOL, axis=1)
        )

    def _restore_best_from_finite(
        self,
        prev_best_f: float,
        prev_best_x: Optional[np.ndarray],
        candidates: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Recompute best_f/best_x safely when raw fitness returned non-finite values."""
        self.best_f = prev_best_f
        self.best_x = prev_best_x
        if values.size == 0:
            return
        finite_idx = np.flatnonzero(np.isfinite(values))
        if finite_idx.size == 0:
            return
        best_local = int(finite_idx[int(np.argmin(values[finite_idx]))])
        best_val = float(values[best_local])
        if best_val < self.best_f:
            self.best_f = best_val
            self.best_x = candidates[best_local].copy()

    def evaluate(self, x: np.ndarray) -> float:
        if self.fe_count >= self.max_fe:
            raise RuntimeError(
                f"Budget exhausted: {self.fe_count}/{self.max_fe} FEs used."
            )
        vec = np.asarray(x, dtype=float).reshape(-1)
        if vec.size != self.d:
            raise ValueError(
                f"Solution dimension mismatch. Expected {self.d}, got {vec.size}"
            )
        if not self._is_in_bounds(vec):
            self.fe_count += 1
            f = float("inf")
            if self.record_convergence:
                self.convergence.append((self.fe_count, self.best_f))
        else:
            prev_best_f = float(self.best_f)
            prev_best_x = self.best_x.copy() if self.best_x is not None else None
            f = float(super().evaluate(vec))
            if not np.isfinite(f):
                f = float("inf")
                self.best_f = prev_best_f
                self.best_x = prev_best_x
                if self.record_convergence and self.convergence:
                    self.convergence[-1] = (self.fe_count, self.best_f)
        if self.record_positions:
            self.tape.append(Frame(
                positions=vec.reshape(1, -1).copy(),
                fitnesses=np.array([f], dtype=float),
                fe_count=self.fe_count,
                best_x=self.best_x.copy() if self.best_x is not None else None,
                best_f=float(self.best_f),
            ))
        else:
            bf = float(self.best_f)
            if not self._history_fe or bf < self._history_best_seen:
                self._history_fe.append(int(self.fe_count))
                self._history_best_f.append(bf)
                self._history_best_seen = bf
        self._emit_progress()
        return f

    def evaluate_batch(self, X: np.ndarray) -> np.ndarray:
        samples = np.asarray(X, dtype=float)
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        elif samples.ndim == 2 and samples.shape[1] != self.d and samples.shape[0] == self.d:
            samples = samples.reshape(1, -1)
        samples = samples.reshape(samples.shape[0], -1)
        if samples.shape[1] != self.d:
            raise ValueError(
                f"Solution dimension mismatch. Expected {self.d}, got {samples.shape[1]}"
            )
        if self.fe_count >= self.max_fe or samples.shape[0] == 0:
            return np.empty(0, dtype=float)

        count = min(samples.shape[0], self.remaining_fe())
        batch = samples[:count]
        if count == 1:
            return np.asarray([self.evaluate(batch[0])], dtype=float)

        fe_before = int(self.fe_count)
        prev_best_f = float(self.best_f)
        prev_best_x = self.best_x.copy() if self.best_x is not None else None

        valid_mask = self._valid_batch_mask(batch)
        if bool(np.all(valid_mask)):
            values = super().evaluate_batch(batch)
            if not bool(np.all(np.isfinite(values))):
                values = np.where(np.isfinite(values), values, np.inf)
                self._restore_best_from_finite(prev_best_f, prev_best_x, batch, values)
        else:
            values = np.full(count, np.inf, dtype=float)
            valid_count = int(np.sum(valid_mask))
            if valid_count == 1:
                idx_v = int(np.flatnonzero(valid_mask)[0])
                v = float(super().evaluate(batch[idx_v]))
                if not np.isfinite(v):
                    v = float("inf")
                    self.best_f = prev_best_f
                    self.best_x = prev_best_x
                values[idx_v] = v
            elif valid_count > 1:
                valid_batch = batch[valid_mask]
                valid_vals = super().evaluate_batch(valid_batch)
                if not bool(np.all(np.isfinite(valid_vals))):
                    valid_vals = np.where(np.isfinite(valid_vals), valid_vals, np.inf)
                    self._restore_best_from_finite(
                        prev_best_f, prev_best_x, valid_batch, valid_vals
                    )
                values[valid_mask] = valid_vals
            invalid_count = count - valid_count
            if invalid_count > 0:
                self.fe_count += invalid_count

        if self.record_positions:
            self.tape.append(Frame(
                positions=batch.copy(),
                fitnesses=np.asarray(values, dtype=float).copy(),
                fe_count=self.fe_count,
                best_x=self.best_x.copy() if self.best_x is not None else None,
                best_f=float(self.best_f),
            ))
        else:
            self._record_compact_batch(values, fe_before + 1)
        self._emit_progress()
        return values

    def _record_compact_batch(self, f: np.ndarray, fe_start: int) -> None:
        f_arr = np.asarray(f, dtype=float).reshape(-1)
        if np.isnan(f_arr).any():
            bf = float(self.best_f)
            if not self._history_fe:
                self._history_fe.append(fe_start)
                self._history_best_f.append(bf)
                self._history_best_seen = bf
            elif bf < self._history_best_seen:
                self._history_fe.append(int(self.fe_count))
                self._history_best_f.append(bf)
                self._history_best_seen = bf
            return
        batch_min = np.minimum.accumulate(f_arr)
        prev_best = self._history_best_seen
        if not self._history_fe:
            first_bf = float(batch_min[0])
            self._history_fe.append(fe_start)
            self._history_best_f.append(first_bf)
            self._history_best_seen = first_bf
            prev_best = first_bf
        if float(batch_min[-1]) < prev_best:
            clipped = np.minimum(batch_min, prev_best)
            prev_vals = np.empty_like(clipped)
            prev_vals[0] = prev_best
            prev_vals[1:] = clipped[:-1]
            for idx in np.flatnonzero(clipped < prev_vals):
                self._history_fe.append(fe_start + int(idx))
                self._history_best_f.append(float(clipped[idx]))
            self._history_best_seen = float(clipped[-1])

    def best_so_far_history(self) -> tuple[List[int], List[float]]:
        """Return ``(fe_counts, best_f_values)`` up to ``self.fe_count``."""
        if self.record_positions:
            return (
                [frame.fe_count for frame in self.tape],
                [float(frame.best_f) for frame in self.tape],
            )
        fe_counts = list(self._history_fe)
        best_seen = list(self._history_best_f)
        if self.fe_count > 0 and (not fe_counts or fe_counts[-1] < self.fe_count):
            fe_counts.append(int(self.fe_count))
            best_seen.append(float(self.best_f))
        return fe_counts, best_seen

    def reset(self) -> None:
        super().reset()
        self.tape = []
        self._history_fe = []
        self._history_best_f = []
        self._history_best_seen = float("inf")

    def _emit_progress(self) -> None:
        if self._progress_callback is not None:
            self._progress_callback(int(self.fe_count), int(self.max_fe))
