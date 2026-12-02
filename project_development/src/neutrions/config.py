"""Shared project paths, configuration, serialization, and CLI setup."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(
    value: str | Path,
    root: str | Path = PROJECT_ROOT,
) -> Path:
    """Resolve a path relative to the project root unless it is absolute."""
    path = Path(value)
    if path.is_absolute():
        return path
    base = Path(root)
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return base / path


def load_config(config_path: str | Path = "training.yaml") -> dict[str, Any]:
    """Load a YAML mapping and validate the shape of known config sections."""
    path = resolve_path(config_path)
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    for section in ("data", "features"):
        if section in config and not isinstance(config[section], dict):
            raise ValueError(f"Expected the {section!r} config section to be a mapping.")
    if "data" not in config:
        raise ValueError(f"Required 'data' config section is missing from {path}.")
    return config


def json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite floats into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def configure_matplotlib_agg() -> None:
    """Select Matplotlib's non-interactive backend for command-line jobs."""
    import matplotlib

    matplotlib.use("Agg")


def configure_named_logger(
    name: str,
    *,
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure console and optional file handlers for a CLI logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s  %(name)-20s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    configured_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_neutrions_configured", False)
    ]
    if not any(getattr(handler, "_neutrions_console", False) for handler in configured_handlers):
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        console._neutrions_configured = True
        console._neutrions_console = True
        logger.addHandler(console)

    if log_file is not None:
        path = resolve_path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        already_configured = any(
            getattr(handler, "_neutrions_log_file", None) == path
            for handler in logger.handlers
        )
        if not already_configured:
            file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
            file_handler.setFormatter(formatter)
            file_handler._neutrions_configured = True
            file_handler._neutrions_log_file = path
            logger.addHandler(file_handler)
    return logger
