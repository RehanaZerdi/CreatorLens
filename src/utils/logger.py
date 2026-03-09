"""
utils/logger.py

Centralized logging setup and config loader.
Every module imports from here. Keeps config parsing out of business logic.
"""

import logging
import os
import yaml
from pathlib import Path


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Returns a named logger with consistent formatting across all modules.
    Colab prints to stdout by default which is fine for notebooks.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def load_config(config_path: str = None) -> dict:
    """
    Loads config.yaml. Resolves path relative to project root.
    Call once at notebook startup, pass dict downstream.

    Usage:
        from src.utils.logger import load_config
        cfg = load_config()
    """
    if config_path is None:
        # Walk up from this file to find config/config.yaml
        here = Path(__file__).resolve()
        # src/utils/logger.py -> project root is 2 levels up
        project_root = here.parent.parent.parent
        config_path = project_root / "config" / "config.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


def resolve_path(relative_path: str, config_path: str = None) -> Path:
    """
    Resolves a path relative to the project root.
    Use this instead of hardcoding paths in modules.
    """
    if config_path is None:
        here = Path(__file__).resolve()
        project_root = here.parent.parent.parent
    else:
        project_root = Path(config_path).parent.parent

    full_path = project_root / relative_path
    full_path.parent.mkdir(parents=True, exist_ok=True)
    return full_path
