"""Algorithm registry and base class for CEC 2027 PORTAL competition entries.

PROTECTED FILE. Do not modify it.

Two algorithm sources are discovered automatically:
  1. Standard PORTAL ``BaseAlgorithm`` wrappers in ``algorithms/<Name>.py``
     (the exact same file format used by PORTAL Studio GUI).
  2. ``CompetitionAlgorithm`` subclasses registered with ``@register_algorithm``
     under ``CEC2027_Competition/algorithms/`` (e.g. ``Example_DE``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import importlib.util
import inspect
from pathlib import Path
import sys
from typing import Any, Callable, ClassVar

import numpy as np

from CEC2027_Competition.instances import REPO_ROOT
from CEC2027_Competition.problems import CompetitionProblem


@dataclass(frozen=True)
class ParameterSpec:
    """Declaration of one algorithm hyperparameter (locked to default across all instances)."""

    name: str
    default: Any
    description: str = ""


class CompetitionAlgorithm(ABC):
    """Base class for all CEC 2027 PORTAL competition algorithms.

    Subclasses must:
      1. Define ``parameter_specs()`` declaring every hyperparameter and its fixed default.
      2. Implement ``run(problem)`` using ONLY ``problem.d``, ``problem.lb``, ``problem.ub``,
         ``problem.max_fe``, ``problem.evaluate(x)``, and ``problem.evaluate_batch(X)``.
      3. Use ``self.rng`` (a seeded ``numpy.random.Generator``) for all randomness so
         competition runs are reproducible under the official seeds.
    """

    name: ClassVar[str] = ""

    def __init__(self, parameters: dict[str, Any] | None = None, seed: int = 0) -> None:
        specs = self.parameter_specs()
        defaults = {key: spec.default for key, spec in specs.items()}
        if parameters:
            unknown = sorted(set(parameters) - set(defaults))
            if unknown:
                raise ValueError(f"Unknown parameters for {self.name or self.__class__.__name__}: {unknown}")
            defaults.update(parameters)
        self.parameters: dict[str, Any] = defaults
        self.seed: int = int(seed)
        self.rng: np.random.Generator = np.random.default_rng(self.seed)

    @classmethod
    def parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {}

    @abstractmethod
    def run(self, problem: CompetitionProblem) -> None:
        """Optimize ``problem`` until ``problem.is_done()`` or early termination."""


class _AlgorithmRegistry:
    def __init__(self) -> None:
        self._items: dict[str, type[CompetitionAlgorithm]] = {}

    def register(self, name: str) -> Callable[[type[CompetitionAlgorithm]], type[CompetitionAlgorithm]]:
        def decorator(cls: type[CompetitionAlgorithm]) -> type[CompetitionAlgorithm]:
            if name in self._items and self._items[name] is not cls:
                raise ValueError(f"Duplicate competition algorithm registration: {name!r}")
            cls.name = name
            self._items[name] = cls
            return cls

        return decorator

    def names(self) -> list[str]:
        return sorted(self._items)

    def get(self, name: str) -> type[CompetitionAlgorithm]:
        if name not in self._items:
            raise KeyError(f"Unknown algorithm {name!r}. Registered: {', '.join(self.names())}")
        return self._items[name]

    def create(self, name: str, *, seed: int) -> CompetitionAlgorithm:
        cls = self.get(name)
        return cls(parameters=None, seed=seed)


algorithm_registry = _AlgorithmRegistry()
register_algorithm = algorithm_registry.register

# 1. Auto-import competition-native algorithms under CEC2027_Competition/algorithms/
import CEC2027_Competition.algorithms  # noqa: E402, F401


# 2. Auto-discover standard PORTAL BaseAlgorithm wrappers under <repo>/algorithms/
_PORTAL_ALG_SKIP = {
    "base_algorithm.py",
    "portal_problem.py",
    "__init__.py",
    "CMA-ES.py",
    "dd-CMA-ES.py",
}
_PORTAL_ALG_DISPLAY = {
    "CMA_ES.py": "CMA-ES",
    "SPSO-2011.py": "SPSO",
}


def _make_portal_adapter(display_name: str, portal_cls: type) -> type[CompetitionAlgorithm]:
    sig = inspect.signature(portal_cls.__init__)
    specs: dict[str, ParameterSpec] = {}
    for pname, param in sig.parameters.items():
        if pname == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.default is not inspect.Parameter.empty:
            val = param.default if isinstance(param.default, (type(None), bool, int, float, str)) else repr(param.default)
            specs[pname] = ParameterSpec(pname, val)

    class _PortalAlgorithmAdapter(CompetitionAlgorithm):
        name: ClassVar[str] = display_name
        _portal_cls: ClassVar[type] = portal_cls
        _specs: ClassVar[dict[str, ParameterSpec]] = specs

        @classmethod
        def parameter_specs(cls) -> dict[str, ParameterSpec]:
            return dict(cls._specs)

        def run(self, problem: CompetitionProblem) -> None:
            self._portal_cls().run(problem)

    _PortalAlgorithmAdapter.__name__ = f"PortalAdapter_{portal_cls.__name__}"
    return _PortalAlgorithmAdapter


def _discover_portal_algorithms() -> None:
    alg_dir = Path(REPO_ROOT) / "algorithms"
    if not alg_dir.is_dir():
        return
    for path_str in (str(REPO_ROOT), str(alg_dir)):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    try:
        from base_algorithm import BaseAlgorithm  # type: ignore
    except Exception:
        return

    base_classes: list[type] = [BaseAlgorithm]
    try:
        from algorithms.base_algorithm import BaseAlgorithm as PkgBaseAlgorithm  # type: ignore
        if PkgBaseAlgorithm is not BaseAlgorithm:
            base_classes.append(PkgBaseAlgorithm)
    except Exception:
        pass
    base_tuple = tuple(base_classes)

    for py_file in sorted(alg_dir.glob("*.py")):
        if py_file.name in _PORTAL_ALG_SKIP or py_file.name.startswith("_"):
            continue
        display_name = _PORTAL_ALG_DISPLAY.get(py_file.name, py_file.stem)
        if display_name in algorithm_registry._items:
            continue
        modname = "cec2027_portal_alg_" + py_file.stem.replace("-", "_").replace(".", "_")
        try:
            spec = importlib.util.spec_from_file_location(modname, str(py_file))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[modname] = mod
            spec.loader.exec_module(mod)
            subclasses = [
                obj for _n, obj in inspect.getmembers(mod, inspect.isclass)
                if issubclass(obj, base_tuple)
                and obj not in base_tuple
                and obj.__module__ == modname
            ]
            if not subclasses:
                continue
            adapter = _make_portal_adapter(display_name, subclasses[0])
            algorithm_registry._items[display_name] = adapter
        except Exception as exc:
            print(
                f"[CEC2027] Warning: skipped algorithms/{py_file.name} ({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            continue


_discover_portal_algorithms()
