# PORTAL

**Platform for Optimization Research, Testing, Analysis, and Learning**

[![Version 2.0.0](https://img.shields.io/badge/version-2.0.0-0078D4?style=flat-square)](https://github.com/EvoMindLab/PORTAL/releases/tag/v2.0.0)
[![Python 3.11 or newer](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#install-and-launch)
[![Tested on Windows x64](https://img.shields.io/badge/tested-Windows%20x64-0078D4?style=flat-square)](#tested-environment)
[![Framework license: MIT](https://img.shields.io/badge/framework%20license-MIT-3DA639?style=flat-square)](LICENSING.md)

[![Studio GUI: PySide6](https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white)](#portal-studio)
[![348 benchmark recipes](https://img.shields.io/badge/recipes-348-E69F00?style=flat-square)](#catalog-and-ready-to-use-suites)
[![Suites: S50, S20, and 30+30](https://img.shields.io/badge/suites-S50%20%7C%20S20%20%7C%2030%2B30-E69F00?style=flat-square)](#catalog-and-ready-to-use-suites)
[![arXiv Part I: 2512.00288](https://img.shields.io/badge/arXiv%20Part%20I-2512.00288-B31B1B?style=flat-square)](https://arxiv.org/abs/2512.00288)
[![arXiv Part II: 2612.35921](https://img.shields.io/badge/arXiv%20Part%20II-2612.35921-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.35921)

PORTAL constructs continuous black-box optimization problems from explicit,
reusable recipes. Its controls cover component geometry, conditioning,
variable interactions, transformations, multiple basins, and block-wise
composition. Use **PORTAL Studio** for interactive authoring, experiments,
and education, or use the Python interfaces and configurable runners.

Repository: <https://github.com/EvoMindLab/PORTAL>

**Documents**

- **Part I:** [A Controllable Landscape Generation Framework for Continuous Optimization](https://arxiv.org/abs/2512.00288)
- **Part II:** [Systematic Benchmark Suite Construction and Experimental Use](https://arxiv.org/abs/2612.35921)
- **User manual:** [PORTAL Studio User Manual](Documentation/UserManual.pdf)

## News

- **December 23, 2026:** [PORTAL Part II](https://arxiv.org/abs/2612.35921) is now
  available on arXiv, presenting systematic benchmark-suite construction and
  experimental use with PORTAL.
- **November 3, 2026:** Released **v2.0.0**
  ([release notes](https://github.com/EvoMindLab/PORTAL/releases/tag/v2.0.0)),
  featuring PORTAL Studio, end-to-end suite-construction and dataset-augmentation
  runners, and the public recipe catalog and curated benchmark suites.
- **2026:** The dynamic version of PORTAL,
  [DynPORTAL](https://doi.org/10.1145/3795101.3805336), is now available in the
  [EDOLAB Python platform](https://github.com/EvoMindLab/EDOLAB/tree/main/PythonVersion).
  It provides configurable landscape changes for evaluating how algorithms
  adapt to dynamic optimization problems. The DynPORTAL paper was published
  at GECCO 2026.
- **2026:** A constrained version of PORTAL,
  [CV-PORTAL](https://doi.org/10.1145/3795101.3805429), was published at GECCO 2026.
  It supports the construction of constrained optimization benchmarks with
  direct control over feasible regions.

## Install and launch

Python **3.11 or newer** is required.

Only `requirements.txt` is needed for normal use. The other files separate
optional additions and development tools so users do not need to install
everything:

| Requirements file | Purpose |
|---|---|
| [requirements.txt](requirements.txt) | Standard installation: Studio, generation and evaluation, Exploratory Landscape Analysis (ELA), built-in optimizer wrappers, and suite construction. |
| [requirements-algorithms.txt](requirements-algorithms.txt) | Optional NiaPy and pymoo libraries for additional optimizer implementations. |
| [requirements-acceleration.txt](requirements-acceleration.txt) | Optional PyTorch evaluator backend; NumPy evaluation does not require it. |
| [requirements-dev.txt](requirements-dev.txt) | Standard requirements plus pytest for running the software tests. |

Install optional additions after the standard requirements.
`requirements-dev.txt` already includes `requirements.txt`, but does not
automatically install either optional addition.

```bash
git clone https://github.com/EvoMindLab/PORTAL.git
cd PORTAL
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Then install and launch from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m portal_studio.gui.app
```

The standard installation includes Studio, ELA, the native algorithm wrappers,
and the PuLP/CBC dependency used for curation. Studio uses **PySide6**, not
PyQt5. No MATLAB or R installation is required. Work from a writable checkout
so that generated instances and run outputs can be saved.

Optional NiaPy and pymoo algorithms:

```bash
python -m pip install -r requirements-algorithms.txt
```

Optional PyTorch acceleration:

```bash
python -m pip install -r requirements-acceleration.txt
```

PyTorch is not needed for the NumPy evaluator. Device-specific PyTorch builds
may require the installation instructions supplied by that project.

## PORTAL Studio

Studio has three workspaces:

- **Generator:** configure blocks, components, and transformations; prepare
  instances; compute ELA features; and save unified JSON files.
- **Experiment:** load prepared or saved instances, configure optimizers and
  repeated runs, inspect progress, and analyze errors and convergence.
- **Education:** author two-dimensional landscapes and replay optimizer
  trajectories on their surface and contour views.

<img src="Figs_manual/1.png" alt="PORTAL Studio Generator workspace" width="960">

<img src="Figs_manual/6.png" alt="PORTAL Studio Experiment workspace" width="960">

<img src="Figs_manual/8.png" alt="Education benchmarking and optimizer playback" width="960">

Start with a small FE budget before scheduling a large experiment. Optional
package-backed algorithms require their corresponding package to be installed.
Individual run failures are reported without turning failed runs into valid
measurements.

The [Studio User Manual](Documentation/UserManual.pdf) explains the controls,
file operations, realization modes, and analysis views. Its
[LaTeX source](Documentation/UserManual.tex) is self-contained with respect to
the companion manuscripts; see [documentation build instructions](Documentation/README.md).

## Catalog and ready-to-use suites

| Directory | Recipes | Purpose |
|---|---:|---|
| `Suite/` | 348 | Full 30-dimensional candidate catalog |
| `Benchmark_S50/` | 50 | Curated comparative suite |
| `Benchmark_S20/` | 20 | Balanced suite, five recipes per structural family |
| `Benchmark_Train30/` | 30 | Training collection |
| `Benchmark_Test30/` | 30 | Disjoint test collection |
| `Instances/` | 4 | Ready-to-load example files |

The full catalog contains 35 untransformed single-component recipes, 103
transformed single-component recipes, 112 multi-component recipes, and 98
multi-block recipes. The suite JSONs are unchanged copies of catalog members.
Training and test membership is disjoint; different named suites may overlap.

The identifier-only [membership manifests](manifests/README.md) identify the
catalog, the 241-recipe retained pool, and the selected collections. They do
not contain ELA measurements, optimizer results, or distance statistics.

**Distribution scope:** this repository supplies reusable software and recipe
definitions. It does not distribute the papers' raw ELA/optimizer datasets,
per-run results, experimental realizations, or private analysis artifacts.
The runners compute new measurements locally when requested.

## Generate and evaluate a recipe in Python

```python
from portal_core.benchmark_generator import benchmark_generator
from portal_core.save_instance import save_instance
from portal_problem import PortalProblem

instance = benchmark_generator(
    Seed=42, Dimension=2, NumComponents=1,
    BaselineMode=3, BaselineType="A", TransformMode=3,
)
# Category membership is declared by the user, not inferred from folders.
instance["_suite"] = {"family": "Family1", "recipe_id": "my_recipe"}
path = save_instance(instance, filename="my_recipe.json", output_dir="my_recipes")

problem = PortalProblem(path, max_fe=100, evaluation_device="numpy")
while not problem.is_done():
    problem.evaluate(problem.random_solution())
print(problem.best_f, problem.fe_count)
```

Every curation input needs a unique recipe identifier and category metadata.
Custom categories can be recorded before saving, for example:

```python
instance["_suite"] = {"family": "MyCategory", "recipe_id": "my_recipe"}
```

Declare the same category names in the runner configuration. A directory may
be flat or nested: folder names do not determine category membership.
Studio exports evaluable instances, but a new custom catalog still needs these
user-declared category labels before curation.

## Construct a benchmark suite

Here, **algorithm performance** (or **optimizer behavior**) means the vectors
of checkpoint errors measured with a fixed optimizer portfolio. The code uses
`performance` for this representation and its processing stage.
New configurations use `[performance]` and `selection.performance_weight`.
Legacy ISA-named configuration keys, CLI flags, and measurement filenames are
accepted only as compatibility inputs; existing datasets are not renamed.

The complete runner performs validation, ELA and algorithm-performance
measurement, feature cleaning/selection and scaling, global de-duplication,
fixed-size selection, and JSON materialization. Optional disjoint train/test
selection is configured independently for the two sides.

First try the bounded demonstration:

```bash
python run_suite_pipeline.py --config examples/suite_smoke.toml --dry-run
python run_suite_pipeline.py --config examples/suite_smoke.toml
```

The demonstration uses eight 2D recipes, reduced measurements, and two worker
processes. Its outputs illustrate execution only; they are not replacements
for the released scientific suites.

For the full catalog, copy `suite_pipeline.example.toml`, edit the copy, and
inspect the plan before running:

```bash
python run_suite_pipeline.py --config suite_pipeline.example.toml --dry-run
```

**The full example is a substantial computation:** its default behavioral
measurement schedules 26,796 optimizer runs, plus ELA extraction. Adjust
budgets, repeat counts, checkpoints, worker counts, suite size, and category
bounds to your needs. Do not use it as an installation test.

See the [complete suite-runner configuration reference](Recipe_Selection/suite_pipeline/README.md)
for stage controls, progress reporting, parallel execution, and resume behavior.
PuLP must have an available CBC backend. Some low-level stage scripts require
explicit input paths; the root runner supplies these automatically.

## Generate a larger dataset from a source suite

The augmentation runner creates Type 3 JSON instances from selected source
recipes. It does **not** run ELA, optimizers, de-duplication, or another selection.

```bash
python run_augmentation_dataset.py --config examples/augmentation_smoke.toml --dry-run
python run_augmentation_dataset.py --config examples/augmentation_smoke.toml
```

The small example generates one instance from each of four source recipes.
For a larger dataset, copy `augmentation_dataset.example.toml` and edit the
source bank, sample count, generation ranges, worker controls, and output path.
Its full example requests 5,000 JSONs and up to 95% of available CPU cores.

See the [augmentation reference](Recipe_Selection/augmentation_pipeline/README.md)
for all controls, the block-local exposure safeguard, and resumable execution.

## Available optimization algorithms

PORTAL Studio exposes three algorithm sources. The lists below reflect the
v2.0.0 registry with the pinned optional packages installed. Counts refer to
registered implementations, not distinct optimization methods: different
sources can provide versions of the same method.

| Source | Registered entries | Installation |
|---|---:|---|
| PORTAL implementations and wrappers | 35 | Included in `requirements.txt`. |
| [NiaPy](https://github.com/NiaOrg/NiaPy) 2.7.1 | 37 | Optional; install `requirements-algorithms.txt`. |
| [pymoo](https://pymoo.org/) 0.6.2 | 5 | Optional; install `requirements-algorithms.txt`. |

The standard CMA-ES wrapper uses [pycma](https://github.com/CMA-ES/pycma)
(`cma` 4.4.4), and IPOP-CMA-ES uses
[cmaes](https://github.com/CyberAgentAILab/cmaes) 0.13.1. Both libraries are
included in the standard requirements. NiaPy and pymoo are separately
installed dependencies; PORTAL exposes the supported subsets below rather
than their entire algorithm catalogs. The pymoo integration is single-objective.

The expandable lists use Studio's selector labels. `NIAPY` and `PYMOO`
prefixes distinguish entries when their names would otherwise overlap.

<details open>
<summary>PORTAL implementations and wrappers: 35 entries</summary>

- **Evolution strategies:** `CMA-ES`, `CMSA-ES`, `ES`, `IPOP-CMA-ES`, `MA-ES`,
  `NES`.
- **Differential evolution:** `DE`, `IMODE`, `JADE`, `jDE`, `jSO`, `L-SRTDE`,
  `LSHADE`, `LSHADE-cnEpSin`, `LSHADE-RSP`, `MadDE`, `NL-SHADE-RSP`, `SaDE`,
  `SHADE`.
- **Particle swarm methods:** `APSO`, `BBPSO`, `CLPSO`, `FIPS`, `GLPSO`,
  `HCLPSO`, `PSO`, `QPSO`, `SLPSO`, `SPSO`, `TAPSO`.
- **Genetic and ensemble methods:** `GA`, `EA4eig`.
- **Direct search and baseline:** `PatternSearch`, `Powell`, `Random Search`.

</details>

<details open>
<summary>Supported NiaPy algorithms: 37 entries</summary>

MTS denotes Multiple Trajectory Search. Dynamic-population variants adjust
the population size; the `v1` suffix identifies NiaPy's corresponding MTS variant.

| Selector label | Algorithm |
|---|---|
| `ANDE` | Differential Evolution with aging individuals |
| `CPSO` | Center Particle Swarm Optimization |
| `DEMTS` | Differential Evolution with MTS |
| `DEMTS1` | Differential Evolution with MTS v1 |
| `DNDE` | Differential Evolution with dynamic population size |
| `DNDEMTS` | Differential Evolution with dynamic population size and MTS |
| `DNDEMTS1` | Differential Evolution with dynamic population size and MTS v1 |
| `DNMSDE` | Multi-strategy Differential Evolution with dynamic population size |
| `DNMSDEMTS` | Multi-strategy Differential Evolution with dynamic population size and MTS |
| `DNMSDEMTS1` | Multi-strategy Differential Evolution with dynamic population size and MTS v1 |
| `ES(1+1)` | (1 + 1) Evolution Strategy |
| `ES(mu+1)` | (mu + 1) Evolution Strategy |
| `ES(mu+lambda)` | (mu + lambda) Evolution Strategy |
| `ES(mu,lambda)` | (mu, lambda) Evolution Strategy |
| `HCA` | Hill Climbing Algorithm |
| `ILSHADE` | Improved L-SHADE |
| `MCPSO` | Mutated Center Particle Swarm Optimization |
| `MCUPSO` | Mutated Center Unified Particle Swarm Optimization |
| `MPSO` | Mutated Particle Swarm Optimization |
| `MSDE` | Multi-strategy Differential Evolution |
| `MSDEMTS` | Multi-strategy Differential Evolution with MTS |
| `MSDEMTS1` | Multi-strategy Differential Evolution with MTS v1 |
| `MSSADE` | Multi-strategy Self-adaptive Differential Evolution |
| `MTS` | Multiple Trajectory Search |
| `MTSV1` | Multiple Trajectory Search v1 |
| `NIAPY CLPSO` | Comprehensive Learning Particle Swarm Optimizer |
| `NIAPY DE` | Differential Evolution |
| `NIAPY GA` | Genetic Algorithm |
| `NIAPY LSHADE` | L-SHADE |
| `NIAPY PSO` | Particle Swarm Optimization |
| `NIAPY SHADE` | SHADE |
| `NMM` | Nelder-Mead Method |
| `OVCPSO` | Opposition-based Particle Swarm Optimization with Velocity Clamping |
| `PSA` | Particle Swarm Algorithm |
| `RS` | Random Search |
| `SA` | Simulated Annealing |
| `SADE` | Self-adaptive Differential Evolution |

</details>

<details open>
<summary>Supported pymoo algorithms: 5 entries</summary>

| Selector label | Algorithm |
|---|---|
| `PYMOO CMA-ES` | Covariance Matrix Adaptation Evolution Strategy |
| `PYMOO DE` | Differential Evolution |
| `PYMOO ES` | Evolution Strategy |
| `PYMOO GA` | Genetic Algorithm |
| `PYMOO PSO` | Particle Swarm Optimization |

</details>

Original method references and source credits remain in the implementation
headers. See the [algorithm notes](algorithms/README.md) for provenance and
separate implementation license terms.

## Add an optimizer

Create a wrapper in `algorithms/` that inherits from `BaseAlgorithm`, implements
`run(problem)`, evaluates through `problem.evaluate` or `evaluate_batch`, and
returns `self._make_result(problem)`. Restart Studio to discover it—no Studio
source files need to be modified. See the manual and `algorithms/DE.py`,
`PSO.py`, and `PatternSearch.py` for examples.

Notes for wrapper authors:

- **Discovery and helpers:** define one `BaseAlgorithm` subclass per file in
  `algorithms/` (both `from base_algorithm import BaseAlgorithm` and
  `from algorithms.base_algorithm import BaseAlgorithm` are supported). Sibling
  helper `.py` modules that do not subclass `BaseAlgorithm` are ignored by
  discovery and can be imported by bare module name.
- **Parameters:** give every constructor argument a default value and standard
  type annotation (`int`, `float`, `bool`, `str`, `Optional[T]`, `Literal[...]`,
  or `Enum`). Studio builds parameter controls automatically, passes your exact
  `__init__` default when `auto` (`None`) fields are left blank, and reads an
  optional class-level `PARAM_SPECS` dict for custom ranges, steps, choices, or
  tooltips.
- **Bounds and batching:** `problem.evaluate` and `problem.evaluate_batch` do
  not clip candidates automatically; repair or clip solutions to
  `[problem.lb, problem.ub]` before evaluating. In Studio, out-of-bounds or
  non-finite (`NaN`/`Inf`) candidates consume 1 FE and return `+inf` without
  updating `best_f`/`best_x`. Handle truncated return arrays from
  `problem.evaluate_batch(X)` when a batch reaches the end of the FE budget.
- **Reproducible randomness:** Studio seeds Python's `random` and legacy
  `np.random` before `run(problem)`. If your algorithm uses
  `np.random.default_rng(...)` or an external RNG, seed it with
  `getattr(problem, "algorithm_seed", None)`.

## Check the installation

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The distributed tests use only the public code and recipes. Tests requiring
NiaPy are skipped when it is not installed. The small runner configurations
above exercise process-based curation and augmentation separately.

### Tested environment

The November 3, 2026 release check used Windows x64, Python 3.14.5, PySide6
6.10.1, and the NumPy evaluator. All 254 distributed tests passed with the
optional NiaPy 2.7.1 and pymoo 0.6.2 packages installed; the small curation
and augmentation examples also completed, including resume checks.
This check did not cover GPU execution or macOS/Linux.

## Citation and licensing

Please cite the [Part I preprint](https://arxiv.org/abs/2512.00288) for PORTAL's
landscape-generation framework and the
[Part II preprint](https://arxiv.org/abs/2612.35921) for benchmark-suite
construction and experimental use, as applicable. Bibliographic entries for
both papers are provided in
[Documentation/manual_references.bib](Documentation/manual_references.bib).
Software citation metadata is in [CITATION.cff](CITATION.cff).

PORTAL-owned framework code is distributed under the [MIT license](LICENSE).
This grant does **not** relicense the bundled optimizer implementations or
other third-party software. See [licensing scope](LICENSING.md),
[optimizer licensing](algorithms/README.md), and
[third-party notices](THIRD_PARTY_NOTICES.md) for their separate terms.
The adapted `pflacco` routines retain their original MIT notice in
`pflacco/LICENSE`.

The [provenance notes](algorithms/PROVENANCE.md) and
[license inventory](algorithms/license_inventory.json) document source credits,
preserved upstream terms, and maintainer-confirmed paper implementations.
The author-derived dd-CMA-ES module is excluded from the public release because
no explicit source-code license was found. The exclusion does not affect the
reported experiments or the algorithms available in Studio.

## Contributions and contacts

- **Mathematical framework, generator, and evaluator:** Danial Yazdani designed
  the mathematical framework, generator, and evaluator, with feedback and
  contributions from Mai Peng and coauthors.
- **Suite generation, realization, workflow, and JSON:** Danial Yazdani designed
  and implemented the suite-generation and realization mechanisms, curation
  workflow, and JSON format and schema, with feedback and contributions from
  coauthors.
- **PORTAL Studio GUI:** Delaram Yazdani designed the GUI, with refinement
  through coauthor feedback and testing.
- **Optimization algorithm implementations:** Mai Peng and Delaram Yazdani
  implemented or adapted the published optimizers for PORTAL. Original method
  references and source acknowledgments are retained with the implementations.
- **Benchmark recipe catalog:** Danial Yazdani and Shima F. Yazdi designed the
  benchmark recipes, with contributions and feedback from coauthors.

For any issues, contact [Danial Yazdani](mailto:danial.yazdani@gmail.com),
[Delaram Yazdani](mailto:delaram.yazdani@yahoo.com), or
[Mai Peng](mailto:pengmai1998@gmail.com).

Copyright (c) 2025-present Danial Yazdani, Delaram Yazdani, Mai Peng,
and PORTAL contributors.
