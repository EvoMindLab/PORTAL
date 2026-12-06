"""Read-only protected-file integrity metadata for PORTAL Studio exports.

Checks ``CEC2027_Competition/protected.sha256`` directly using stdlib SHA-256
with CRLF-to-LF normalization (matching ``CEC2027_Competition.verify``) without
importing ``CEC2027_Competition`` or running eager algorithm discovery.
"""
from __future__ import annotations

import hashlib
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

from portal_studio import __version__ as PORTAL_VERSION

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_REL = Path("CEC2027_Competition") / "protected.sha256"
_PROTECTED_DIRS = ("portal_core",)


def _sha256_normalized(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_protected_integrity(repo_root: Path | None = None) -> dict[str, Any] | None:
    """Return protected-file verification metadata, or ``None`` if no manifest exists."""
    root = _REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    manifest_path = root / _MANIFEST_REL
    if not manifest_path.is_file():
        return None

    expected: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest_val, rel = line.split(maxsplit=1)
            expected[rel.strip()] = digest_val.strip()

    actual: dict[str, str] = {}
    for rel in expected:
        p = root / rel
        if p.is_file():
            actual[rel] = _sha256_normalized(p)
    for rel_dir in _PROTECTED_DIRS:
        base = root / rel_dir
        if base.is_dir():
            for item in sorted(base.rglob("*.py")):
                if "__pycache__" not in item.parts:
                    rel = item.relative_to(root).as_posix()
                    if rel not in actual:
                        actual[rel] = _sha256_normalized(item)

    issues = [
        f"modified: {rel}"
        for rel in sorted(expected)
        if rel in actual and actual[rel] != expected[rel]
    ]
    issues += [f"missing: {rel}" for rel in sorted(set(expected) - set(actual))]
    issues += [f"added: {rel}" for rel in sorted(set(actual) - set(expected))]

    return {
        "protected_manifest_sha256": _sha256_normalized(manifest_path),
        "protected_files_verified": len(issues) == 0,
        "protected_files_count": len(expected),
        "issues": issues,
        "evaluation_device": os.environ.get("PORTAL_EVALUATION_DEVICE", "auto"),
        "portal_version": PORTAL_VERSION,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
