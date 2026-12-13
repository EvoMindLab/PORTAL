# IEEE CEC 2027 Competition on Continuous Single-Objective Black-Box Optimization with PORTAL

Official guide for evaluating and submitting continuous single-objective black-box optimizers on twenty 30-dimensional problems (`Benchmark_S20`) using **PORTAL Studio**.

**Workflow at a glance:**
1. Clone the official competition release, install dependencies, and verify protected files.
2. Add your algorithm in `algorithms/YourAlgoName.py`.
3. Run all 20 problems in **PORTAL Studio** and export the results archive.
4. Package, validate, and email your submission `.zip`.

---

## Setup

Requires **Python 3.11+**. Run all commands from the **root `PORTAL/` directory** (not inside `CEC2027_Competition/`). Check out the official competition release tag (`cec2027-v1.0`, matching the locked `protected.sha256` manifest):

```bash
git clone https://github.com/EvoMindLab/PORTAL.git
cd PORTAL
git checkout cec2027-v1.0
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies and verify that all 44 protected competition files are unmodified:

```bash
python -m pip install -r requirements.txt
python -m CEC2027_Competition.verify
```

---

## Benchmark Protocol & Problems

| Setting | Value |
| :--- | :--- |
| **Suite** | `Benchmark_S20` (`P01–P20`, 20 problems) |
| **Dimension & Bounds** | $D = 30$, domain $[-100, 100]^{30}$ |
| **Runs per problem** | `31` matched Type 1 realizations (`sample_id = 1..31`, base seed `42`) |
| **Evaluation budget** | `1,000,000` FEs per run |
| **Algorithm seeds** | `42..72` (set **Seed = Manual** and **Algorithm seed = 42** in PORTAL Studio) |
| **Error threshold** | $10^{-8}$ |

| Problems | Landscape Family |
| :--- | :--- |
| `P01–P05` | Unimodal single-component |
| `P06–P10` | Transformed single-component |
| `P11–P15` | Multi-component |
| `P16–P20` | Multi-block composition |

<details>
<summary>Exact recipe files in <code>Benchmark_S20/</code> (P01–P20)</summary>

| Problem | Recipe File | Problem | Recipe File |
| :--- | :--- | :--- | :--- |
| `P01` | `f01_r007.json` | `P11` | `f03_r016.json` |
| `P02` | `f01_r008.json` | `P12` | `f03_r021.json` |
| `P03` | `f01_r022.json` | `P13` | `f03_r052.json` |
| `P04` | `f01_r026.json` | `P14` | `f03_r055.json` |
| `P05` | `f01_r031.json` | `P15` | `f03_r077.json` |
| `P06` | `f02_r005.json` | `P16` | `f04_r011.json` |
| `P07` | `f02_r040.json` | `P17` | `f04_r079.json` |
| `P08` | `f02_r043.json` | `P18` | `f04_r084.json` |
| `P09` | `f02_r067.json` | `P19` | `f04_r090.json` |
| `P10` | `f02_r068.json` | `P20` | `f04_r095.json` |

</details>

---

## Step 1: Add Your Algorithm

Create `algorithms/YourAlgoName.py` defining a single `BaseAlgorithm` subclass with default values on all constructor parameters and a `run(problem)` method:

```python
import numpy as np
from base_algorithm import BaseAlgorithm


class YourAlgoName(BaseAlgorithm):
    def __init__(self, pop_size: int = 30):
        super().__init__(name="YourAlgoName")
        self.pop_size = pop_size

    def run(self, problem):
        rng = np.random.default_rng(getattr(problem, "algorithm_seed", None))
        while not problem.is_done():
            X = rng.uniform(problem.lb, problem.ub, size=(self.pop_size, problem.d))
            X = np.clip(X, problem.lb, problem.ub)
            fitness = problem.evaluate_batch(X)
            # Update your algorithm state (final batch may be shorter than pop_size)
        return self._make_result(problem)
```

Key requirements:
- **One class per file:** Match the filename (`YourAlgoName.py`), class name, and `super().__init__(name="YourAlgoName")`.
- **Default parameters:** Give every `__init__` parameter a default value (no required arguments).
- **Bounds & batching:** Clip or repair candidates to `[problem.lb, problem.ub]` before evaluating (out-of-bounds or `NaN`/`Inf` points cost 1 FE and return `+inf`); prefer `evaluate_batch(X)` for speed.
- **Reproducibility:** Seed any custom RNG (such as `np.random.default_rng`) from `getattr(problem, "algorithm_seed", None)`.

*For helper modules, optional GUI parameter hints (`PARAM_SPECS`), and full solver wrapper details, see **Adding a Solver to the GUI** in [Documentation/UserManual.pdf](../Documentation/UserManual.pdf).*

---

## Step 2: Run the Benchmark in PORTAL Studio

Test on one or two instances with a small FE budget first before launching the full benchmark.

1. **Launch PORTAL Studio** from the repository root:
   ```bash
   python -m portal_studio.gui.app
   ```
2. **Load all 20 competition instances** in the **Experiment** tab:
   - Click **Load Instance** and multi-select all 20 JSON files in `Benchmark_S20/`.
3. **Select your algorithm and official protocol:**
   - **Source:** `PORTAL`
   - **Algorithm:** `YourAlgoName` *(keep default initial parameters unchanged across all 20 problems)*
   - **Number of runs:** `31`
   - **FE Budget:** `1,000,000`
   - **Seed:** `Manual` → **Algorithm seed:** `42`
   - **Realisation:** `Type 1`
4. **Queue, run, and export:**
   - Select each of the 20 `Benchmark_S20` instances in **Problem instance** and click **+ Add Task** (20 tasks total).
   - Select all 20 tasks in **Pending Tasks**, choose **Process Pool** and your worker count, and click **Run Selected Tasks**.
   - Once all 20 tasks finish, select them in **Finished Tasks** and click **Export Selected Results** to save your `finished_results.portal-results.zip` archive.

---

## Rules & Ranking

### Rules
- **Official release and settings:** Run all experiments on the official competition release (`cec2027-v1.0`) in **PORTAL Studio** with the competition settings; do not change the random seeds, realization settings, or evaluation budget.
- **Unmodified platform:** Keep the platform core, `Benchmark_S20/`, and `CEC2027_Competition/` unchanged (`python -m CEC2027_Competition.verify` must pass on all 44 protected files).
- **No per-problem tuning (parameter adaptation allowed):** All 20 problems must be run using the same initial configuration and parameter-control rules. Parameter adaptation during a run is permitted as part of the algorithm.
- **Black-box evaluation only:** Use only the problem interface (`d`, `lb`, `ub`, `max_fe`, `evaluate`, `evaluate_batch`); do not read recipe JSON files or access internal problem parameters.
- **Multiple submissions and eligibility:** Participants may submit more than one algorithm only if the submissions are substantially different methods rather than minor revisions or parameter variants. Both unpublished and previously published algorithms are eligible.
- **Source code verification:** Submitted source code remains confidential and will not be published. Organizers audit submissions and re-run the top three ranked algorithms on an unmodified copy of the repository to confirm reproducibility.
- **Optional PORTAL Studio inclusion:** Authors of the top three algorithms may optionally request to have their algorithm included in PORTAL Studio, provided it is documented in a published paper or arXiv preprint and they grant permission to distribute the code. Inclusion is subject to compatibility review and approval by the PORTAL team.
- **Disqualification:** Disqualified entries are removed, and all pairwise scores and final rankings are recalculated using the remaining valid entries.

### Ranking
1. **Error capping:** On each problem $j \in \{1,\dots,20\}$ and run $r \in \{1,\dots,31\}$, performance is measured by the final absolute error $E_{j,r} = |f_{j,r}^{\mathrm{best}} - f_{j,r}^{\star}|$. Runs with $E_{j,r} \le 10^{-8}$ are considered solved and set to `0` ($\tilde{E}_{j,r} = 0$) before comparison.
2. **Pairwise statistical ranking:** On each problem (`P01–P20`), all pairwise comparisons among the submitted entries are evaluated across the 31 matched runs using a **two-sided paired Wilcoxon signed-rank test**, with **Holm–Bonferroni correction applied separately within each problem** ($\alpha = 0.05$). Each statistically significant win (lower error) scores `+1`, no significant difference scores `0`, and a statistically significant loss scores `-1`. Overall winners are ranked by the total pairwise score $S(a)$ summed across all 20 problems and all other valid entries (highest score wins). Separate scores for each of the four problem families are also reported for reference.
3. **Tie-breakers:** Exact ties in $S(a)$ are broken in order by:
   - **Mean Friedman rank across the 20 problems:** On each problem $j$, summarize each valid entry's 31 capped final errors $\{\tilde{E}_{j,r}\}_{r=1}^{31}$ by their median. Rank all valid entries on each problem from lowest to highest median error (rank `1` is best, assigning average ranks/midranks to equal values), then take the arithmetic mean of the ranks across the 20 problems.
   - **Mean normalized checkpoint error:** Over the six checkpoints $\mathcal{B} = \{30\text{k}, 50\text{k}, 100\text{k}, 200\text{k}, 300\text{k}, 1\text{M}\}$, cap each best-so-far error $\tilde{E}_{j,r}(t)$ (setting values $\le 10^{-8}$ to `0`) and divide by the problem's deterministic PORTAL `reference_scale` $S_j^{\mathrm{ref}}$ (invariant under Type 1 shifts and recorded automatically by PORTAL Studio). Average arithmetically across all $20 \times 6 \times 31$ entries:
     $$\bar{E}_{\mathrm{norm}}(a) = \frac{1}{20 \times 6 \times 31} \sum_{j=1}^{20} \sum_{t \in \mathcal{B}} \sum_{r=1}^{31} \frac{\tilde{E}_{j,r}(t)}{S_j^{\mathrm{ref}}}.$$

---

## Step 3: Package, Validate & Submit

Create one `.zip` archive per algorithm named `<YourAlgoName>.zip` containing your algorithm code, description, and exported PORTAL Studio results archive:

```text
<YourAlgoName>.zip
├── algorithms/
│   ├── YourAlgoName.py                    # Your BaseAlgorithm subclass
│   └── ...                                # Optional sibling helper .py modules
├── requirements.txt                       # Optional: only if extra Python packages are needed
├── description.pdf                        # Title, authors/affiliations, short overview (initial parameters), and P01–P20 table
└── finished_results.portal-results.zip    # Exported PORTAL Studio results archive
```

Validate your submission archive locally before sending it:

```bash
python -m CEC2027_Competition.validate_submission YourAlgoName.zip
```

- **Deadline:** `5 July 2027`
- **Email:** delaram.yazdani@yahoo.com
- **Subject:** `[PORTAL-CEC2027] Submission - <YourAlgoName>`

---

## Support

- **Questions & Issues:** Open an issue on [GitHub Issues](https://github.com/EvoMindLab/PORTAL/issues) or email delaram.yazdani@yahoo.com.
