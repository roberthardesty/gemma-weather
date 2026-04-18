"""Shared tool-schema builder.

``build_tools()`` returns the JSON schemas for the ForecastClient getter
methods in the format FunctionGemma's chat template expects. It is the single
source of truth for the tool surface — both the training dataset generator
and the inference server derive their tools list from it.

``transformers`` is imported lazily so that the stub / test paths don't need
the full transformers + torch install.
"""
from __future__ import annotations

from typing import Any

from .forecast_client import ForecastClient, TOOL_METHOD_NAMES


def build_tools() -> list[dict[str, Any]]:
    """Return the JSON schema for every ForecastClient getter method.

    The schemas are produced via ``transformers.utils.get_json_schema``,
    which introspects signature type hints and the Google-style docstring on
    each method. Keeping this function the canonical tool surface means a
    signature change in :class:`ForecastClient` propagates automatically.
    """
    # Lazy import: keeps the stub path free of a heavy dependency.
    from transformers.utils import get_json_schema  # type: ignore[import-not-found]

    # Dummy lat/long — we only need bound methods for introspection; no
    # network calls happen during schema build.
    client = ForecastClient(0.0, 0.0)
    return [get_json_schema(getattr(client, name)) for name in TOOL_METHOD_NAMES]
