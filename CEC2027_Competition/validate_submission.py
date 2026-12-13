"""Validate a CEC 2027 PORTAL competition submission ZIP (CLI or PORTAL Studio).

PROTECTED FILE. Do not modify it.

Performs static (non-executing) validation of a packaged submission archive
before emailing it to the organizers:
  - Checks ``algorithms/<YourAlgo>.py`` syntax and ``BaseAlgorithm`` subclass
    definition via AST (never executes untrusted submission code).
  - Checks ``description.pdf`` is present and begins with ``%PDF-``.
  - Validates either CLI results (``summary.sqlite`` + ``trend.sqlite``) or an
    exported PORTAL Studio results ZIP (standalone or nested inside the
    submission archive) against the official protocol and ``protected.sha256``.

Usage (from the root of the PORTAL repository):
    python -m CEC2027_Competition.validate_submission <YourAlgoName>.zip
    python -m CEC2027_Competition.validate_submission studio_export.zip --results-only
"""
from __future__ import annotations

import argparse
import ast
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import zipfile
from typing import Any

from CEC2027_Competition import verify
from CEC2027_Competition.instances import (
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
)

STUDIO_CHECKPOINTS = tuple(cp for cp in CHECKPOINTS if cp < MAX_FE)


def _check_algorithm_ast(source_text: str, rel_name: str) -> tuple[bool, str | None]:
    """Return (has_base_algorithm_subclass, error_message) via static AST check."""
    try:
        tree = ast.parse(source_text, filename=rel_name)
    except SyntaxError as exc:
        return False, f"{rel_name}: syntax error on line {exc.lineno}: {exc.msg}"

    found = False
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        base_names = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                base_names.append(base.id)
            elif isinstance(base, ast.Attribute):
                base_names.append(base.attr)
        if "BaseAlgorithm" in base_names:
            methods = {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if "run" not in methods:
                return False, f"{rel_name}: class {node.name} inherits BaseAlgorithm but lacks run(self, problem)."
            found = True
    return found, None


def _validate_cli_results(
    summary_path: Path,
    trend_path: Path | None,
    *,
    expected_manifest_sha: str,
    allow_smoke: bool,
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    info: dict[str, Any] = {"results_format": "cli"}

    with closing(sqlite3.connect(summary_path)) as cx:
        if cx.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            errors.append("summary.sqlite failed SQLite integrity check.")
            return errors, warnings, info
        tables = {r[0] for r in cx.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for req in ("meta", "runs", "checkpoints"):
            if req not in tables:
                errors.append(f"summary.sqlite is missing required table '{req}'.")
        if errors:
            return errors, warnings, info

        row = cx.execute("SELECT value FROM meta WHERE key='cec2027'").fetchone()
        if not row:
            errors.append("summary.sqlite is missing 'cec2027' metadata.")
            return errors, warnings, info
        meta = json.loads(row[0])
        info["algorithm"] = meta.get("algorithm")
        info["runs"] = meta.get("runs")
        info["max_fe"] = meta.get("max_fe")
        info["instances"] = len(meta.get("instances") or [])

        if meta.get("protected_manifest_sha256") != expected_manifest_sha:
            errors.append(
                f"summary.sqlite manifest digest mismatch: got {str(meta.get('protected_manifest_sha256'))[:16]}, "
                f"expected {expected_manifest_sha[:16]}."
            )
        if meta.get("suite") != SUITE_NAME:
            errors.append(f"Expected suite {SUITE_NAME!r}, got {meta.get('suite')!r}.")
        if meta.get("dimension") != DIMENSION:
            errors.append(f"Expected dimension {DIMENSION}, got {meta.get('dimension')}.")
        if meta.get("realization_type") != REALIZATION_TYPE:
            errors.append(f"Expected realization_type {REALIZATION_TYPE!r}, got {meta.get('realization_type')!r}.")
        if meta.get("realization_base_seed") != REALIZATION_BASE_SEED:
            errors.append(
                f"Expected realization_base_seed {REALIZATION_BASE_SEED}, got {meta.get('realization_base_seed')}."
            )

        if not allow_smoke:
            if not meta.get("valid_submission"):
                errors.append("summary.sqlite is marked valid_submission=false (smoke or partial run).")
            if meta.get("runs") != RUN_NUMBER:
                errors.append(f"Expected {RUN_NUMBER} runs per problem, got {meta.get('runs')}.")
            if meta.get("max_fe") != MAX_FE:
                errors.append(f"Expected max_fe={MAX_FE}, got {meta.get('max_fe')}.")
            if list(meta.get("instances") or []) != list(INSTANCES):
                errors.append(
                    f"Expected all {len(INSTANCES)} problems ({next(iter(INSTANCES))}..{list(INSTANCES)[-1]}), "
                    f"got {len(meta.get('instances') or [])}."
                )
            if list(meta.get("algorithm_seeds") or []) != list(ALGORITHM_SEEDS):
                errors.append("algorithm_seeds do not match the official 42..72 schedule.")
            if list(meta.get("realization_sample_ids") or []) != list(REALIZATION_SAMPLE_IDS):
                errors.append("realization_sample_ids do not match the official 1..31 schedule.")
        elif not meta.get("valid_submission"):
            warnings.append("Development/smoke CLI results accepted only because --allow-smoke was passed.")

        expected_instances = list(meta.get("instances") or []) if allow_smoke else list(INSTANCES)
        expected_runs = int(meta.get("runs") or 0) if allow_smoke else RUN_NUMBER
        expected_max_fe = int(meta.get("max_fe") or 0) if allow_smoke else MAX_FE
        expected_ckpts = list(meta.get("checkpoints") or []) if allow_smoke else list(CHECKPOINTS)

        run_rows = cx.execute(
            "SELECT problem_name, run_index, sample_id, algorithm_seed, fe_used, final_error "
            "FROM runs ORDER BY problem_name, run_index"
        ).fetchall()
        expected_total = len(expected_instances) * expected_runs
        if len(run_rows) != expected_total:
            errors.append(f"Expected {expected_total} rows in runs, found {len(run_rows)}.")
        for pname, ridx, sid, seed, fe_used, err in run_rows:
            if not isinstance(err, (int, float)) or not math.isfinite(err) or err < 0:
                errors.append(f"Invalid final_error for {pname} run {ridx}: {err!r}.")
                break
            if fe_used is None or fe_used < 1 or fe_used > expected_max_fe:
                errors.append(f"Invalid fe_used for {pname} run {ridx}: {fe_used!r} (max {expected_max_fe}).")
                break
            if not allow_smoke and (sid != ridx or seed != ALGORITHM_SEEDS[ridx - 1]):
                errors.append(f"Unexpected seed/sample_id for {pname} run {ridx}: sid={sid}, seed={seed}.")
                break

        ckpt_count = cx.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        expected_ckpts_total = expected_total * len(expected_ckpts)
        if ckpt_count != expected_ckpts_total:
            errors.append(f"Expected {expected_ckpts_total} checkpoint rows, found {ckpt_count}.")

    if trend_path is None or not trend_path.is_file():
        errors.append("Missing trend.sqlite alongside summary.sqlite.")
    else:
        with closing(sqlite3.connect(trend_path)) as cx:
            if cx.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                errors.append("trend.sqlite failed SQLite integrity check.")
            else:
                trow = cx.execute("SELECT value FROM meta WHERE key='cec2027'").fetchone()
                if not trow:
                    errors.append("trend.sqlite is missing 'cec2027' metadata.")
                else:
                    tmeta = json.loads(trow[0])
                    if tmeta.get("protected_manifest_sha256") != expected_manifest_sha:
                        errors.append("trend.sqlite manifest digest does not match official protected.sha256.")
                t_probs = {r[0] for r in cx.execute("SELECT DISTINCT problem_name FROM trend")}
                missing_t = sorted(set(expected_instances) - t_probs)
                if missing_t:
                    errors.append(f"trend.sqlite is missing problems: {missing_t}.")

    return errors, warnings, info


def _validate_studio_zip(
    studio_zip_path: Path,
    *,
    expected_manifest_sha: str,
    allow_smoke: bool,
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    info: dict[str, Any] = {"results_format": "portal_studio"}

    with tempfile.TemporaryDirectory(prefix="cec2027-validate-") as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(studio_zip_path) as zf:
            names = zf.namelist()
            if "manifest.json" not in names:
                return ["Studio results ZIP is missing manifest.json."], warnings, info
            manifest = json.loads(zf.read("manifest.json"))
            if manifest.get("format") != "portal-finished-results" or manifest.get("version") != 1:
                return ["Studio ZIP manifest has unsupported format/version."], warnings, info
            zf.extractall(root)

        integrity = manifest.get("integrity")
        if not isinstance(integrity, dict):
            errors.append(
                "Studio ZIP manifest.json is missing 'integrity' metadata "
                "(re-export with the current PORTAL Studio release)."
            )
        else:
            if not integrity.get("protected_files_verified"):
                issues = integrity.get("issues") or ["unverified protected files"]
                errors.append(f"Studio ZIP failed protected-file integrity check: {issues}.")
            if integrity.get("protected_manifest_sha256") != expected_manifest_sha:
                errors.append(
                    f"Studio ZIP manifest digest mismatch: got {str(integrity.get('protected_manifest_sha256'))[:16]}, "
                    f"expected {expected_manifest_sha[:16]}."
                )
            eval_dev = str(integrity.get("evaluation_device", "auto")).lower()
            if eval_dev not in ("numpy", "auto"):
                warnings.append(f"Studio export recorded PORTAL_EVALUATION_DEVICE={eval_dev!r}; official protocol uses 'numpy'.")

        records = manifest.get("tasks")
        if not isinstance(records, list) or not records:
            errors.append("Studio ZIP contains no finished tasks.")
            return errors, warnings, info

        expected_recipes = {spec.recipe_id: name for name, spec in INSTANCES.items()}
        seen_recipes: dict[str, int] = {}
        algos: set[str] = set()
        param_sigs: set[str] = set()

        for entry in records:
            task = entry.get("task") or {}
            bundle_rel = entry.get("bundle")
            algo = task.get("algorithm")
            if algo:
                algos.add(str(algo))
            param_sigs.add(json.dumps(task.get("algorithm_params") or {}, sort_keys=True))

            comp_label = str(task.get("composite_label") or "")
            comp_path = str(task.get("composite_path") or "")
            matched_recipe = None
            for rid in expected_recipes:
                if rid in comp_label or rid in Path(comp_path).name:
                    matched_recipe = rid
                    break
            if matched_recipe is None:
                errors.append(f"Task {task.get('label')!r} does not match any Benchmark_S20 recipe ({comp_label!r}).")
            else:
                seen_recipes[matched_recipe] = seen_recipes.get(matched_recipe, 0) + 1

            if task.get("status") != "completed":
                errors.append(f"Task {task.get('label')!r} is not completed (status={task.get('status')!r}).")
            if task.get("realization_type") != REALIZATION_TYPE:
                errors.append(
                    f"Task {task.get('label')!r} used realization_type={task.get('realization_type')!r}, "
                    f"expected {REALIZATION_TYPE!r}."
                )
            if task.get("seed_strategy") != "fixed" or task.get("master_seed") != ALGORITHM_SEEDS[0]:
                errors.append(
                    f"Task {task.get('label')!r} must use Manual seed {ALGORITHM_SEEDS[0]} "
                    f"(got strategy={task.get('seed_strategy')!r}, master_seed={task.get('master_seed')!r})."
                )

            if not allow_smoke:
                if task.get("runs") != RUN_NUMBER or task.get("runs_done") != RUN_NUMBER or task.get("runs_failed") != 0:
                    errors.append(
                        f"Task {task.get('label')!r} requires {RUN_NUMBER} completed runs with 0 failures "
                        f"(got runs={task.get('runs')}, done={task.get('runs_done')}, failed={task.get('runs_failed')})."
                    )
                if task.get("fe_budget") != MAX_FE:
                    errors.append(
                        f"Task {task.get('label')!r} used fe_budget={task.get('fe_budget')}, expected {MAX_FE}."
                    )

            if not bundle_rel or not (root / bundle_rel / "summary.sqlite").is_file():
                errors.append(f"Task {task.get('label')!r} is missing its summary.sqlite bundle.")
                continue

            with closing(sqlite3.connect(root / bundle_rel / "summary.sqlite")) as cx:
                uid = task.get("runset_uid")
                run_rows = cx.execute(
                    "SELECT run_index, seed, fe_used, final_error FROM runs WHERE runset_uid=? ORDER BY run_index",
                    (uid,),
                ).fetchall()
                exp_runs = int(task.get("runs") or 0) if allow_smoke else RUN_NUMBER
                exp_budget = int(task.get("fe_budget") or 0) if allow_smoke else MAX_FE
                if len(run_rows) != exp_runs:
                    errors.append(f"Task {task.get('label')!r}: expected {exp_runs} run rows, found {len(run_rows)}.")
                for ridx, seed, fe_used, err in run_rows:
                    if not isinstance(err, (int, float)) or not math.isfinite(err) or err < 0:
                        errors.append(f"Task {task.get('label')!r} run {ridx}: invalid final_error={err!r}.")
                        break
                    if fe_used is None or fe_used < 1 or fe_used > exp_budget:
                        errors.append(f"Task {task.get('label')!r} run {ridx}: invalid fe_used={fe_used!r}.")
                        break
                    if not allow_smoke and seed != ALGORITHM_SEEDS[ridx]:
                        errors.append(f"Task {task.get('label')!r} run {ridx}: expected seed {ALGORITHM_SEEDS[ridx]}, got {seed}.")
                        break
                if not allow_smoke:
                    ckpts = {
                        r[0]
                        for r in cx.execute(
                            "SELECT DISTINCT checkpoint_fe FROM performance_checkpoints WHERE runset_uid=?",
                            (uid,),
                        )
                    }
                    missing_ckpts = sorted(set(STUDIO_CHECKPOINTS) - ckpts)
                    if missing_ckpts:
                        errors.append(
                            f"Task {task.get('label')!r} is missing performance_checkpoints: {missing_ckpts}."
                        )

        if len(algos) != 1:
            errors.append(f"Submission must contain exactly 1 algorithm, found: {sorted(algos)}.")
        if len(param_sigs) != 1:
            errors.append("Hyperparameters differ across problems; a single fixed configuration is required.")
        info["algorithm"] = next(iter(algos), None)
        info["tasks"] = len(records)

        if not allow_smoke:
            missing_r = sorted(set(expected_recipes) - set(seen_recipes))
            dup_r = sorted(r for r, c in seen_recipes.items() if c > 1)
            if missing_r:
                errors.append(f"Missing Benchmark_S20 recipes ({len(missing_r)}): {missing_r[:5]}{'...' if len(missing_r) > 5 else ''}.")
            if dup_r:
                errors.append(f"Duplicate tasks for Benchmark_S20 recipes: {dup_r}.")
        else:
            warnings.append("Development/smoke Studio results accepted only because --allow-smoke was passed.")

    return errors, warnings, info


def validate_submission_archive(
    archive_path: Path,
    *,
    results_only: bool = False,
    allow_smoke: bool = False,
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    info: dict[str, Any] = {"archive": str(archive_path)}

    if not archive_path.is_file():
        return [f"File not found: {archive_path}"], warnings, info
    if not zipfile.is_zipfile(archive_path):
        return [f"Not a valid ZIP archive: {archive_path}"], warnings, info

    expected_manifest_sha = verify.manifest_digest()

    with zipfile.ZipFile(archive_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if len(names) != len(set(names)):
            errors.append("ZIP archive contains duplicate file entries.")

        # Direct standalone PORTAL Studio results ZIP
        if "manifest.json" in names:
            s_errs, s_warns, s_info = _validate_studio_zip(
                archive_path,
                expected_manifest_sha=expected_manifest_sha,
                allow_smoke=allow_smoke,
            )
            errors.extend(s_errs)
            warnings.extend(s_warns)
            info.update(s_info)
            if not results_only:
                errors.append(
                    "Archive is a standalone Studio results ZIP; full submission must also package "
                    "algorithms/<YourAlgo>.py and description.pdf (pass --results-only to check only results)."
                )
            return errors, warnings, info

        # Standard packaged competition submission ZIP
        if not results_only:
            algo_files = [
                n for n in names
                if n.endswith(".py")
                and (n.startswith("algorithms/") or "/algorithms/" in n)
                and not Path(n).name.startswith("_")
            ]
            if not algo_files:
                errors.append("Missing algorithm file under algorithms/<YourAlgoName>.py.")
            else:
                valid_solvers = []
                for af in algo_files:
                    src = zf.read(af).decode("utf-8", errors="replace")
                    ok_ast, ast_err = _check_algorithm_ast(src, af)
                    if ast_err:
                        errors.append(ast_err)
                    elif ok_ast:
                        valid_solvers.append(af)
                if not valid_solvers:
                    errors.append(
                        f"None of {algo_files} defines a BaseAlgorithm subclass with a run() method."
                    )
                info["algorithm_files"] = valid_solvers

            pdf_files = [n for n in names if Path(n).name.lower() == "description.pdf"]
            if not pdf_files:
                errors.append("Missing description.pdf.")
            else:
                pdf_bytes = zf.read(pdf_files[0])
                if not pdf_bytes.startswith(b"%PDF-"):
                    errors.append(f"{pdf_files[0]} does not appear to be a valid PDF file.")

        # Locate CLI SQLite pair or nested Studio results ZIP
        summary_members = [n for n in names if Path(n).name == "summary.sqlite"]
        trend_members = [n for n in names if Path(n).name == "trend.sqlite"]
        nested_zips = [n for n in names if n.lower().endswith(".zip")]

        with tempfile.TemporaryDirectory(prefix="cec2027-sub-") as tmp:
            root = Path(tmp)
            if summary_members:
                if len(summary_members) > 1:
                    errors.append(f"Expected 1 summary.sqlite, found {summary_members}.")
                sum_p = root / "summary.sqlite"
                sum_p.write_bytes(zf.read(summary_members[0]))
                tr_p = None
                if trend_members:
                    tr_p = root / "trend.sqlite"
                    tr_p.write_bytes(zf.read(trend_members[0]))
                c_errs, c_warns, c_info = _validate_cli_results(
                    sum_p,
                    tr_p,
                    expected_manifest_sha=expected_manifest_sha,
                    allow_smoke=allow_smoke,
                )
                errors.extend(c_errs)
                warnings.extend(c_warns)
                info.update(c_info)
            elif nested_zips:
                studio_zip = None
                for nz in nested_zips:
                    candidate = root / Path(nz).name
                    candidate.write_bytes(zf.read(nz))
                    if zipfile.is_zipfile(candidate):
                        with zipfile.ZipFile(candidate) as inner:
                            if "manifest.json" in inner.namelist():
                                studio_zip = candidate
                                break
                if studio_zip is None:
                    errors.append("Found nested .zip file(s) but none is a PORTAL Studio results archive.")
                else:
                    s_errs, s_warns, s_info = _validate_studio_zip(
                        studio_zip,
                        expected_manifest_sha=expected_manifest_sha,
                        allow_smoke=allow_smoke,
                    )
                    errors.extend(s_errs)
                    warnings.extend(s_warns)
                    info.update(s_info)
            else:
                errors.append(
                    "Submission ZIP contains neither CLI results (summary.sqlite + trend.sqlite) "
                    "nor an exported PORTAL Studio results ZIP."
                )

    return errors, warnings, info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m CEC2027_Competition.validate_submission",
        description="Validate a packaged CEC 2027 PORTAL submission ZIP (CLI or PORTAL Studio).",
    )
    parser.add_argument("archive", type=Path, help="Path to <YourAlgoName>.zip (or Studio results ZIP with --results-only).")
    parser.add_argument(
        "--results-only",
        action="store_true",
        help="Validate only the benchmark results (skip algorithms/*.py and description.pdf checks).",
    )
    parser.add_argument(
        "--allow-smoke",
        action="store_true",
        help="Allow smoke/partial development runs to test archive packaging (NOT a valid submission).",
    )
    args = parser.parse_args(argv)

    errors, warnings, info = validate_submission_archive(
        args.archive,
        results_only=args.results_only,
        allow_smoke=args.allow_smoke,
    )
    for w in warnings:
        print(f"WARNING: {w}")
    if errors:
        print(f"INVALID SUBMISSION ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    label = "VALID SMOKE/DEV ARCHIVE (not an official submission)" if args.allow_smoke else "VALID SUBMISSION"
    print(f"{label}: {args.archive}")
    print(f"  format={info.get('results_format')}, algorithm={info.get('algorithm')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
