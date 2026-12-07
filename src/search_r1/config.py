"""YAML configuration helpers and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file as a dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_work_subdirs(cfg: dict[str, Any], work_dir_override: str | None = None) -> dict[str, Path]:
    """Resolve standard work subdirectories from a config dictionary."""
    paths_cfg = cfg.get("paths", {})
    work_dir = Path(work_dir_override or paths_cfg.get("work_dir", "./work"))
    return {
        "work_dir": work_dir,
        "corpus_dir": work_dir / paths_cfg.get("corpus_subdir", "corpus"),
        "splits_dir": work_dir / paths_cfg.get("splits_subdir", "splits"),
        "index_dir": work_dir / paths_cfg.get("index_subdir", "indexes"),
        "eval_dir": work_dir / paths_cfg.get("eval_output_subdir", "eval_results"),
        "drive_dir": Path(paths_cfg.get("drive_dir", "./drive_backup")),
    }
