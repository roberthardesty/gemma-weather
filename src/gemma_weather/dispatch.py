"""Dispatch a parsed function call against a :class:`ForecastClient`.

Even if the fine-tuned model hallucinates a function name, the allowlist here
prevents it from calling anything the training contract didn't sanction.
"""
from __future__ import annotations

import inspect
from typing import Any

from .forecast_client import ForecastClient, TOOL_METHOD_NAMES

_ALLOWED: frozenset[str] = frozenset(TOOL_METHOD_NAMES)


def dispatch(
    client: ForecastClient, name: str, arguments: dict[str, Any]
) -> Any:
    """Call ``client.<name>(**arguments)`` if ``name`` is allowlisted.

    Raises:
        KeyError: ``name`` is not in the allowlist (including the
            ``unsupported`` sentinel the model is trained to emit for
            off-topic queries).
        TypeError: arguments don't match the target method's signature.
        RuntimeError: the underlying cache is not yet populated. Surfaced
            unchanged so the HTTP layer can translate it to a 503.
    """
    if name not in _ALLOWED:
        raise KeyError(name)
    fn = getattr(client, name)
    sig = inspect.signature(fn)
    try:
        bound = sig.bind(**arguments)
    except TypeError as e:
        raise TypeError(str(e)) from e
    bound.apply_defaults()
    return fn(*bound.args, **bound.kwargs)
