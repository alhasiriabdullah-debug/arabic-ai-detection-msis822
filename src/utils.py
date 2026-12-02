"""Common project utilities and path helpers."""

from pathlib import Path
from typing import Dict, Iterable, Union

import json
import random

import numpy as np


PathLike = Union[str, Path]


def get_project_root(start: PathLike = ".") -> Path:
    """Find the repository root from a starting path.

    Args:
        start: File or directory from which to start searching.

    Returns:
        Absolute repository root.

    Raises:
        FileNotFoundError: If no project root markers are found.
    """
    path = Path(start).expanduser().resolve()
    if path.is_file():
        path = path.parent
    for candidate in (path, *path.parents):
        if (candidate / "requirements.txt").is_file() and (candidate / "src").is_dir():
            return candidate
    raise FileNotFoundError("Could not find the project root.")


def get_project_paths(project_root: PathLike = ".") -> Dict[str, Path]:
    """Return standard project directories as absolute paths."""
    root = get_project_root(project_root)
    return {
        "root": root,
        "raw": root / "data" / "raw",
        "processed": root / "data" / "processed",
        "external": root / "data" / "external",
        "notebooks": root / "notebooks",
        "src": root / "src",
        "models": root / "models",
        "figures": root / "reports" / "figures",
        "presentations": root / "reports" / "presentations",
        "docs": root / "docs",
    }


def ensure_project_directories(paths: Iterable[Path]) -> None:
    """Create project directories when they do not exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def set_random_seed(seed: int = 42) -> None:
    """Set reproducible seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def save_json(value: object, path: PathLike) -> Path:
    """Save a JSON-compatible value and return the output path."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return output
