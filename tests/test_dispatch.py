"""Tests for :func:`gemma_weather.dispatch.dispatch`."""
from __future__ import annotations

import httpx
import pytest

from gemma_weather.dispatch import dispatch
from gemma_weather.forecast_client import ForecastClient, TOOL_METHOD_NAMES

from .fixtures import FAKE_OPEN_METEO_PAYLOAD


def _primed_client() -> ForecastClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=FAKE_OPEN_METEO_PAYLOAD)

    client = ForecastClient(
        1.0,
        2.0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.refresh()
    return client


def test_dispatches_no_arg_getter():
    client = _primed_client()
    out = dispatch(client, "get_current_conditions", {})
    assert isinstance(out, str)
    assert "63 degrees" in out


def test_dispatches_with_day_offset():
    client = _primed_client()
    out = dispatch(client, "get_detailed_summary", {"day_offset": 1})
    assert isinstance(out, str)
    assert "tomorrow" in out
    # weather_code 61 → "light rain".
    assert "light rain" in out


def test_dispatches_with_default_day_offset():
    client = _primed_client()
    # day_offset defaults to 0 → "today".
    out = dispatch(client, "get_detailed_summary", {})
    assert "today" in out


def test_dispatches_hourly_forecast():
    client = _primed_client()
    out = dispatch(client, "get_hourly_forecast", {"hour_offset": 0})
    assert out.startswith("This hour")


def test_unknown_name_raises_key_error():
    client = _primed_client()
    with pytest.raises(KeyError):
        dispatch(client, "get_stock_price", {"ticker": "GOOG"})


def test_unsupported_sentinel_raises_key_error():
    client = _primed_client()
    with pytest.raises(KeyError):
        dispatch(client, "unsupported", {})


def test_quick_summary_no_longer_exposed():
    # The old surface had get_quick_summary — after the voice-friendly
    # refactor only get_current_conditions / detailed / hourly are allowed.
    client = _primed_client()
    with pytest.raises(KeyError):
        dispatch(client, "get_quick_summary", {"day_offset": 1})


def test_bad_arg_name_raises_type_error():
    client = _primed_client()
    with pytest.raises(TypeError):
        dispatch(client, "get_detailed_summary", {"days_from_now": 1})


def test_missing_required_arg_raises_type_error():
    client = _primed_client()
    with pytest.raises(TypeError):
        dispatch(client, "get_hourly_forecast", {})


def test_every_allowlisted_name_dispatches():
    """Smoke test: every name in the allowlist must at least be callable."""
    client = _primed_client()
    minimal_args: dict[str, dict] = {
        "get_hourly_forecast": {"hour_offset": 0},
    }
    for name in TOOL_METHOD_NAMES:
        out = dispatch(client, name, minimal_args.get(name, {}))
        assert isinstance(out, str)


def test_dispatch_with_no_cache_raises_runtime_error():
    # Fresh client, no refresh.
    client = ForecastClient(1.0, 2.0)
    with pytest.raises(RuntimeError):
        dispatch(client, "get_current_conditions", {})
