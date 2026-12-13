"""Run a competition algorithm on the locked PORTAL CEC 2027 suite and write submission files.

PROTECTED FILE. Do not modify it.

From the root of the PORTAL repository:

    python -m CEC2027_Competition.run --algorithm <Name> [--max-parallel-runs N] [--output-dir DIR]
    python -m CEC2027_Competition.run --algorithm <Name> --smoke      # quick check, not a valid submission
    python -m CEC2027_Competition.run --list-algorithms               # list registered algorithms

Every instance is evaluated over 31 matched Type 1 (``center_beta``) realizations with the fixed
official seeds of ``instances.py`` and the algorithm's default parameters. The output folder
``<output-dir>/<Name>/`` (default ``CEC2027_Competition/results/<Name>/``) contains:

    summary.sqlite      per-run raw error, normalised error, checkpoint errors, success flag,
                        seeds, platform info, and ``protected.sha256`` manifest digest
    trend.sqlite        mean and median error convergence curves for every competition problem

Before running, all protected files are checked against ``protected.sha256``; the run is refused
when any protected file differs from the official release.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import platform
import random
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from CEC2027_Competition import verify
from CEC2027_Competition.instances import (
    ACCEPTED_ERROR,
    ALGORITHM_SEEDS,
    CHECKPOINTS,
    DIMENSION,
    INSTANCES,
    MAX_FE,
    REALIZATION_BASE_SEED,
    REALIZATION_SAMPLE_IDS,
    REALIZATION_TYPE,
    RUN_NUMBER,
    SUITE_NAME,
    TREND_STEP,
)

SUMMARY_DB_NAME = "summary.sqlite"
TREND_DB_NAME = "trend.sqlite"
PROGRESS_LOG_NAME = ".progress.jsonl"
OUTPUT_FILES = (SUMMARY_DB_NAME, TREND_DB_NAME)

SMOKE_RUNS = 2
SMOKE_MAX_FE = 2_000
SMOKE_CHECKPOINTS = (500, 1_000, 2_000)
SMOKE_TREND_STEP = 500


def _execute_single_run(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one (problem, run_index) pair inside a worker process."""
    from CEC2027_Competition.problems import create_problem
    from CEC2027_Competition.registration import algorithm_registry

    name = str(task["problem_name"])
    run_index = int(task["run_index"])
    sample_id = int(task["sample_id"])
    algo_name = str(task["algorithm"])
    algo_seed = int(task["algorithm_seed"])
    smoke = bool(task["smoke"])

    problem = create_problem(
        name,
        sample_id=sample_id,
        max_fe=SMOKE_MAX_FE if smoke else None,
        checkpoints=SMOKE_CHECKPOINTS if smoke else CHECKPOINTS,
        trend_step=SMOKE_TREND_STEP if smoke else TREND_STEP,
        _allow_smoke_override=smoke,
    )
    problem.algorithm_seed = int(algo_seed)
    algorithm = algorithm_registry.create(algo_name, seed=algo_seed)

    # Seed both Python stdlib and NumPy legacy RNG right before run() so
    # BaseAlgorithm wrappers behave identically in CLI and PORTAL Studio GUI.
    random.seed(algo_seed)
    np.random.seed(algo_seed)

    t0 = time.perf_counter()
    algorithm.run(problem)
    elapsed = time.perf_counter() - t0

    metrics = problem._finalize_metrics()
    spec = INSTANCES[name]
    return {
        "problem_name": name,
        "recipe_id": spec.recipe_id,
        "family": spec.family,
        "run_index": run_index,
        "sample_id": sample_id,
        "algorithm_seed": algo_seed,
        "wall_time_seconds": float(elapsed),
        "success": int(float(metrics["final_error"]) <= ACCEPTED_ERROR),
        **metrics,
    }


def _write_summary_db(path: Path, results: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE runs (
                problem_name TEXT NOT NULL,
                recipe_id TEXT NOT NULL,
                family TEXT NOT NULL,
                run_index INTEGER NOT NULL,
                sample_id INTEGER NOT NULL,
                algorithm_seed INTEGER NOT NULL,
                fe_used INTEGER NOT NULL,
                best_f REAL NOT NULL,
                f_opt REAL NOT NULL,
                final_error REAL NOT NULL,
                reference_scale REAL,
                normalised_error REAL,
                success INTEGER NOT NULL,
                wall_time_seconds REAL NOT NULL,
                PRIMARY KEY (problem_name, run_index)
            );
            CREATE TABLE checkpoints (
                problem_name TEXT NOT NULL,
                run_index INTEGER NOT NULL,
                fe INTEGER NOT NULL,
                error REAL NOT NULL,
                PRIMARY KEY (problem_name, run_index, fe)
            );
            """
        )
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?)",
            ("cec2027", json.dumps(metadata, indent=2, sort_keys=True)),
        )
        for row in results:
            conn.execute(
                """
                INSERT INTO runs (
                    problem_name, recipe_id, family, run_index, sample_id, algorithm_seed,
                    fe_used, best_f, f_opt, final_error, reference_scale, normalised_error,
                    success, wall_time_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["problem_name"],
                    row["recipe_id"],
                    row["family"],
                    row["run_index"],
                    row["sample_id"],
                    row["algorithm_seed"],
                    row["fe_used"],
                    row["best_f"],
                    row["f_opt"],
                    row["final_error"],
                    row["reference_scale"],
                    row["normalised_error"],
                    row["success"],
                    row["wall_time_seconds"],
                ),
            )
            for fe, err in sorted(row["checkpoints"].items()):
                conn.execute(
                    "INSERT INTO checkpoints (problem_name, run_index, fe, error) VALUES (?, ?, ?, ?)",
                    (row["problem_name"], row["run_index"], int(fe), float(err)),
                )
        conn.commit()
    finally:
        conn.close()


def _write_trend_db(path: Path, names: list[str], results: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    by_problem: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    for row in results:
        by_problem[row["problem_name"]].append(row)

    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE trend (
                problem_name TEXT NOT NULL,
                fe INTEGER NOT NULL,
                mean_error REAL NOT NULL,
                median_error REAL NOT NULL,
                std_error REAL NOT NULL,
                PRIMARY KEY (problem_name, fe)
            );
            """
        )
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?)",
            ("cec2027", json.dumps(metadata, indent=2, sort_keys=True)),
        )
        for name in names:
            rows = by_problem[name]
            if not rows:
                continue
            fe_grid = [fe for fe, _ in rows[0]["trend"]]
            matrix = np.asarray([[err for _, err in r["trend"]] for r in rows], dtype=float)
            means = np.mean(matrix, axis=0)
            medians = np.median(matrix, axis=0)
            stds = np.std(matrix, axis=0, ddof=1) if matrix.shape[0] > 1 else np.zeros_like(means)
            for fe, m, med, sd in zip(fe_grid, means, medians, stds):
                conn.execute(
                    "INSERT INTO trend (problem_name, fe, mean_error, median_error, std_error) VALUES (?, ?, ?, ?, ?)",
                    (name, int(fe), float(m), float(med), float(sd)),
                )
        conn.commit()
    finally:
        conn.close()


def _load_progress_log(
    path: Path,
    *,
    expected_header: dict[str, Any],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load previously completed runs from ``.progress.jsonl`` when ``--resume`` is set."""
    if not path.is_file():
        return {}
    completed: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            record = json.loads(line)
            if line_no == 1 and record.get("_progress_header"):
                header = record["_progress_header"]
                for key, expected_val in expected_header.items():
                    if header.get(key) != expected_val:
                        raise ValueError(
                            f"Cannot resume from {path}: mismatch on {key!r} "
                            f"(found {header.get(key)!r}, expected {expected_val!r})."
                        )
                continue
            if "checkpoints" in record:
                record["checkpoints"] = {int(k): float(v) for k, v in record["checkpoints"].items()}
            if "trend" in record:
                record["trend"] = [(int(fe), float(err)) for fe, err in record["trend"]]
            completed[(str(record["problem_name"]), int(record["run_index"]))] = record
    return completed


def _append_progress_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, allow_nan=True) + "\n")
        handle.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m CEC2027_Competition.run",
        description="Run a registered algorithm on the locked CEC 2027 PORTAL competition suite.",
    )
    parser.add_argument("--algorithm", default=None, help="Registry name of the algorithm to run.")
    parser.add_argument("--list-algorithms", action="store_true", help="List all registered competition algorithms.")
    parser.add_argument("--max-parallel-runs", type=int, default=1, help="Number of worker processes.")
    parser.add_argument("--output-dir", type=Path, default=verify.COMPETITION_ROOT / "results")
    parser.add_argument(
        "--instances",
        default=None,
        help="Comma-separated subset such as P01,P20 (development only; submissions require all instances).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"Quick check ({SMOKE_RUNS} runs of {SMOKE_MAX_FE} FEs per instance; not a valid submission).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing full-run result folder.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from completed entries saved in .progress.jsonl.",
    )
    args = parser.parse_args(argv)

    if args.list_algorithms:
        from CEC2027_Competition.registration import algorithm_registry
        print("Registered algorithms:", ", ".join(algorithm_registry.names()))
        return 0
    if not args.algorithm:
        parser.error("the following arguments are required: --algorithm")
    if args.max_parallel_runs < 1:
        print("--max-parallel-runs must be at least 1.")
        return 1

    # 1. Verify SHA-256 integrity of all protected files before importing user algorithms
    issues = verify.check()
    if issues:
        print("Refusing to run: the protected competition files differ from the official release.")
        for issue in issues:
            print(f"  {issue}")
        return 1

    from CEC2027_Competition.registration import algorithm_registry

    if args.algorithm not in algorithm_registry.names():
        print(f"Unknown algorithm {args.algorithm!r}. Registered: {', '.join(algorithm_registry.names())}")
        return 1

    names = list(INSTANCES) if args.instances is None else [item.strip() for item in args.instances.split(",") if item.strip()]
    if not names:
        print(f"No instances specified. Valid names: {next(iter(INSTANCES))} .. {list(INSTANCES)[-1]}.")
        return 1
    unknown = [name for name in names if name not in INSTANCES]
    if unknown:
        print(f"Unknown instances {unknown}. Valid names: {next(iter(INSTANCES))} .. {list(INSTANCES)[-1]}.")
        return 1

    complete = args.instances is None and not args.smoke
    suffix = "" if complete else ("_smoke" if args.smoke else "_partial")
    folder = args.output_dir / f"{args.algorithm}{suffix}"
    folder.mkdir(parents=True, exist_ok=True)

    existing = [folder / name for name in OUTPUT_FILES if (folder / name).exists()]
    if existing and complete and not args.overwrite and not args.resume:
        print(f"{folder} already holds the results of a full run; pass --overwrite to replace them.")
        return 1
    if not args.resume:
        for path in existing:
            path.unlink()

    runs = SMOKE_RUNS if args.smoke else RUN_NUMBER
    manifest_sha = verify.manifest_digest()
    progress_path = folder / PROGRESS_LOG_NAME
    progress_header = {
        "algorithm": args.algorithm,
        "suite": SUITE_NAME,
        "smoke": bool(args.smoke),
        "max_fe": SMOKE_MAX_FE if args.smoke else MAX_FE,
        "runs": runs,
        "instances": names,
        "protected_manifest_sha256": manifest_sha,
    }

    completed_map: dict[tuple[str, int], dict[str, Any]] = {}
    if args.resume and progress_path.is_file():
        try:
            completed_map = _load_progress_log(progress_path, expected_header=progress_header)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    else:
        if progress_path.exists():
            progress_path.unlink()
        _append_progress_record(progress_path, {"_progress_header": progress_header})

    all_tasks = [
        {
            "algorithm": args.algorithm,
            "problem_name": name,
            "run_index": run_idx,
            "sample_id": REALIZATION_SAMPLE_IDS[run_idx - 1],
            "algorithm_seed": ALGORITHM_SEEDS[run_idx - 1],
            "smoke": bool(args.smoke),
        }
        for name in names
        for run_idx in range(1, runs + 1)
    ]
    tasks = [
        t for t in all_tasks if (t["problem_name"], t["run_index"]) not in completed_map
    ]

    total = len(all_tasks)
    resumed_count = len(completed_map)
    workers = max(1, int(args.max_parallel_runs))
    started = time.time()
    results: list[dict[str, Any]] = list(completed_map.values())

    if resumed_count:
        print(
            f"Resuming {args.algorithm}: {resumed_count}/{total} runs already saved, "
            f"{len(tasks)} remaining (workers={workers})...",
            flush=True,
        )
    else:
        print(
            f"Running {args.algorithm} on {len(names)} instances ({SUITE_NAME}) x {runs} runs "
            f"({SMOKE_MAX_FE if args.smoke else MAX_FE:,} FEs/run, workers={workers})...",
            flush=True,
        )

    done = resumed_count
    try:
        if workers == 1:
            for task in tasks:
                res = _execute_single_run(task)
                done += 1
                results.append(res)
                _append_progress_record(progress_path, res)
                print(
                    f"[{done}/{total}] {res['problem_name']} ({res['recipe_id']}) run {res['run_index']}: "
                    f"err = {res['final_error']:.3e} ({res['wall_time_seconds']:.2f}s)",
                    flush=True,
                )
        elif tasks:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_execute_single_run, task) for task in tasks]
                for fut in as_completed(futures):
                    res = fut.result()
                    done += 1
                    results.append(res)
                    _append_progress_record(progress_path, res)
                    print(
                        f"[{done}/{total}] {res['problem_name']} ({res['recipe_id']}) run {res['run_index']}: "
                        f"err = {res['final_error']:.3e} ({res['wall_time_seconds']:.2f}s)",
                        flush=True,
                    )
    except Exception as exc:
        print(
            f"Run aborted after {done}/{total} completed runs ({type(exc).__name__}: {exc}). "
            f"Completed progress was saved to {progress_path}; re-run with --resume to continue.",
            file=sys.stderr,
        )
        return 1

    # Replace any stale final DBs only once all runs have succeeded.
    for path in existing:
        if path.exists():
            path.unlink()

    # Sort deterministically by problem order then run_index
    order = {name: i for i, name in enumerate(names)}
    results.sort(key=lambda r: (order[r["problem_name"]], r["run_index"]))

    metadata = {
        "competition": "IEEE CEC 2027 PORTAL Continuous Black-Box Optimization",
        "suite": SUITE_NAME,
        "algorithm": args.algorithm,
        "algorithm_parameters": algorithm_registry.create(args.algorithm, seed=0).parameters,
        "valid_submission": complete,
        "instances": names,
        "dimension": DIMENSION,
        "runs": runs,
        "max_fe": SMOKE_MAX_FE if args.smoke else MAX_FE,
        "checkpoints": list(SMOKE_CHECKPOINTS if args.smoke else CHECKPOINTS),
        "accepted_error": ACCEPTED_ERROR,
        "realization_type": REALIZATION_TYPE,
        "realization_base_seed": REALIZATION_BASE_SEED,
        "realization_sample_ids": list(REALIZATION_SAMPLE_IDS[:runs]),
        "algorithm_seeds": list(ALGORITHM_SEEDS[:runs]),
        "protected_manifest_sha256": manifest_sha,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_time_seconds": round(time.time() - started, 2),
    }

    _write_summary_db(folder / SUMMARY_DB_NAME, results, metadata)
    _write_trend_db(folder / TREND_DB_NAME, names, results, metadata)
    if progress_path.exists():
        progress_path.unlink()

    print(f"Wrote {folder}" + ("" if complete else " (development run — not a valid submission)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
