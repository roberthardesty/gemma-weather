"""Environment-driven configuration.

All knobs live here so tests can patch a single module. Everything has a
sensible default — no ``.env`` file is required.
"""
from __future__ import annotations

import os


def _getenv_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None else default


def _getenv_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None else default


def _getenv_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


LATITUDE: float = _getenv_float("LATITUDE", 37.7749)
LONGITUDE: float = _getenv_float("LONGITUDE", -122.4194)
REFRESH_INTERVAL_MINUTES: int = _getenv_int("REFRESH_INTERVAL_MINUTES", 15)
OPEN_METEO_BASE_URL: str = os.environ.get(
    "OPEN_METEO_BASE_URL", "https://api.open-meteo.com/v1/forecast"
)
HTTP_TIMEOUT_SECONDS: float = _getenv_float("HTTP_TIMEOUT_SECONDS", 10.0)

MODEL_PATH: str = os.environ.get("MODEL_PATH", "training/adapters/v1")
USE_STUB_MODEL: bool = _getenv_bool("USE_STUB_MODEL", False)
