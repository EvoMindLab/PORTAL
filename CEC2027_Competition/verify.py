"""Verify that all protected competition files are unmodified via SHA-256 digests.

Protected files are:
  - Core PORTAL modules (``portal_core/*.py``, ``portal_problem.py``,
    ``portal_studio/experiment_runner/normalisation.py``, ``algorithms/base_algorithm.py``)
  - The locked competition suite manifest and recipe JSON files (``manifests/<suite>.csv``
    and every JSON listed in ``INSTANCES``)
  - The competition scripts (``instances.py``, ``problems.py``, ``registration.py``,
    ``run.py``, ``verify.py``, ``__init__.py``)

Line endings are normalized (CRLF -> LF) before hashing so Windows, macOS, and Linux
checkouts produce identical SHA-256 digests.

Usage (from the root of the PORTAL repository):
    python -m CEC2027_Competition.verify                    # verify integrity
    python -m CEC2027_Competition.verify --write-manifest   # organizer-only: rebuild protected.sha256
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from CEC2027_Competition.instances import INSTANCES, REPO_ROOT, SUITE_MANIFEST_PATH

COMPETITION_ROOT = Path(__file__).resolve().parent
MANIFEST = COMPETITION_ROOT / "protected.sha256"

PLATFORM_PROTECTED_FILES = (
    "portal_problem.py",
    "algorithms/base_algorithm.py",
    "portal_studio/experiment_runner/normalisation.py",
)
PLATFORM_PROTECTED_DIRS = ("portal_core",)
COMPETITION_PROTECTED_FILES = (
    "CEC2027_Competition/__init__.py",
    "CEC2027_Competition/instances.py",
    "CEC2027_Competition/problems.py",
    "CEC2027_Competition/registration.py",
    "CEC2027_Competition/run.py",
    "CEC2027_Competition/validate_submission.py",
    "CEC2027_Competition/verify.py",
    "CEC2027_Competition/algorithms/__init__.py",
)


def protected_files(repo_root: Path = REPO_ROOT) -> dict[str, Path]:
    """Return sorted mapping ``repo_relative_posix_path -> Path`` for every protected file."""
    entries: dict[str, Path] = {}

    for rel in PLATFORM_PROTECTED_FILES:
        entries[rel] = repo_root / rel

    for rel_dir in PLATFORM_PROTECTED_DIRS:
        base = repo_root / rel_dir
        if base.is_dir():
            for item in sorted(base.rglob("*.py")):
                if "__pycache__" not in item.parts:
                    entries[item.relative_to(repo_root).as_posix()] = item

    # Locked suite manifest CSV + every recipe JSON in the competition suite
    manifest_rel = SUITE_MANIFEST_PATH.relative_to(repo_root).as_posix()
    entries[manifest_rel] = SUITE_MANIFEST_PATH
    for spec in INSTANCES.values():
        entries[spec.rel_path] = spec.json_path

    for rel in COMPETITION_PROTECTED_FILES:
        entries[rel] = repo_root / rel

    return dict(sorted(entries.items()))


def digest(path: Path) -> str:
    """Compute cross-platform SHA-256 hex digest with CRLF normalized to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def compute(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    result: dict[str, str] = {}
    for rel, path in protected_files(repo_root).items():
        if path.is_file():
            result[rel] = digest(path)
    return result


def write_manifest(repo_root: Path = REPO_ROOT, manifest_path: Path = MANIFEST) -> Path:
    """Write ``protected.sha256`` (used by organizers when preparing a competition release)."""
    digests = compute(repo_root)
    lines = [f"{value}  {rel}\n" for rel, value in digests.items()]
    manifest_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return manifest_path


def read_manifest(manifest_path: Path = MANIFEST) -> dict[str, str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing SHA-256 manifest: {manifest_path}. "
            "Organizers can generate it with `python -m CEC2027_Competition.verify --write-manifest`."
        )
    expected: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value, rel = line.split(maxsplit=1)
            expected[rel.strip()] = value.strip()
    return expected


def compare(expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    """Return one message per modified, missing, or unexpected protected file."""
    issues = [f"modified: {rel}" for rel in sorted(expected) if rel in actual and actual[rel] != expected[rel]]
    issues += [f"missing: {rel}" for rel in sorted(set(expected) - set(actual))]
    issues += [f"added: {rel}" for rel in sorted(set(actual) - set(expected))]
    return issues


def check(repo_root: Path = REPO_ROOT, manifest_path: Path = MANIFEST) -> list[str]:
    """Return a list of integrity problems; empty when every protected file is intact."""
    return compare(read_manifest(manifest_path), compute(repo_root))


def manifest_digest(manifest_path: Path = MANIFEST) -> str:
    """Return the SHA-256 digest of ``protected.sha256`` itself (stored in result bundles)."""
    return digest(manifest_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m CEC2027_Competition.verify",
        description="Verify SHA-256 digests of all protected PORTAL CEC 2027 competition files.",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Organizer-only: regenerate protected.sha256 from the current repository files.",
    )
    args = parser.parse_args(argv)

    if args.write_manifest:
        out = write_manifest()
        count = len(read_manifest(out))
        print(f"Wrote {out} covering {count} protected files (manifest {manifest_digest(out)[:16]}).")
        return 0

    issues = check()
    if issues:
        print("The protected competition files differ from the official release:")
        for issue in issues:
            print(f"  {issue}")
        print("Restore them (for example with `git checkout -- <file>`) before running the competition.")
        return 1

    count = len(read_manifest())
    print(f"All {count} protected files are unmodified (manifest {manifest_digest()[:16]}).")
    print(f"Repository: {REPO_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
