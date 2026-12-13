"""Example competition baseline: L-SHADE.

Wraps PORTAL's built-in ``algorithms.LSHADE.L_SHADE`` with its standard CEC defaults.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ALGO_DIR = Path(__file__).resolve().parents[3] / "algorithms"
if str(_ALGO_DIR) not in sys.path:
    sys.path.insert(0, str(_ALGO_DIR))

from algorithms.LSHADE import L_SHADE
from CEC2027_Competition.problems import CompetitionProblem
from CEC2027_Competition.registration import CompetitionAlgorithm, ParameterSpec, register_algorithm


@register_algorithm("Example_LSHADE")
class ExampleLSHADE(CompetitionAlgorithm):
    """Adaptive DE with Linear Population Size Reduction (L-SHADE) baseline."""

    @classmethod
    def parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "p": ParameterSpec("p", 0.11, "pbest fraction."),
            "arc_rate": ParameterSpec("arc_rate", 1.4, "External archive size multiplier."),
            "H": ParameterSpec("H", 5, "Historical memory size."),
            "min_pop": ParameterSpec("min_pop", 4, "Minimum population size."),
            "init_pop_rate": ParameterSpec("init_pop_rate", 18, "Initial population multiplier (rate * D)."),
        }

    def run(self, problem: CompetitionProblem) -> None:
        solver = L_SHADE(
            p=float(self.parameters["p"]),
            arc_rate=float(self.parameters["arc_rate"]),
            H=int(self.parameters["H"]),
            min_pop=int(self.parameters["min_pop"]),
            init_pop_rate=int(self.parameters["init_pop_rate"]),
        )
        solver.run(problem)
