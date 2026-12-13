"""Example competition baseline: Classical Differential Evolution (DE/rand/1/bin).

Wraps PORTAL's built-in ``algorithms.DE.Classic_DE`` with one fixed parameter setting.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ALGO_DIR = Path(__file__).resolve().parents[3] / "algorithms"
if str(_ALGO_DIR) not in sys.path:
    sys.path.insert(0, str(_ALGO_DIR))

from algorithms.DE import Classic_DE
from CEC2027_Competition.problems import CompetitionProblem
from CEC2027_Competition.registration import CompetitionAlgorithm, ParameterSpec, register_algorithm


@register_algorithm("Example_DE")
class ExampleDE(CompetitionAlgorithm):
    """Canonical DE/rand/1/bin baseline."""

    @classmethod
    def parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "pop_size": ParameterSpec("pop_size", 100, "Population size NP."),
            "F": ParameterSpec("F", 0.5, "Differential weight F."),
            "CR": ParameterSpec("CR", 0.9, "Binomial crossover rate CR."),
        }

    def run(self, problem: CompetitionProblem) -> None:
        solver = Classic_DE(
            pop_size=int(self.parameters["pop_size"]),
            F=float(self.parameters["F"]),
            CR=float(self.parameters["CR"]),
        )
        solver.run(problem)
