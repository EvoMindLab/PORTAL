"""Auto-discover competition algorithm packages.

PROTECTED FILE. Do not modify it.

Every subfolder here that does not start with ``_`` or ``.`` and contains an
``algorithm.py`` file is imported automatically so its ``@register_algorithm``
decorator registers it with ``CEC2027_Competition.registration.algorithm_registry``.
"""

from importlib import import_module
from pathlib import Path

for _folder in sorted(Path(__file__).parent.iterdir()):
    if _folder.is_dir() and not _folder.name.startswith(("_", ".")) and (_folder / "algorithm.py").is_file():
        import_module(f"{__name__}.{_folder.name}.algorithm")
