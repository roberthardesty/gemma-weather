"""Tool schema list used by the training scripts.

This is a thin re-export of :func:`gemma_weather.tools.build_tools` so the
training pipeline and the inference server agree on one source of truth for
the tool surface. Keep this file import-cheap: do not import ``transformers``
at module scope — ``build_tools`` lazy-imports it.
"""
from __future__ import annotations

from gemma_weather.tools import build_tools

__all__ = ["build_tools"]
