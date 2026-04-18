"""Tests for :class:`gemma_weather.forecast_client.ForecastClient`.

Uses ``httpx.MockTransport`` so nothing touches the real Open-Meteo API.

All getters return voice-friendly strings, so assertions here are substring
checks on the key numbers and phrases rather than exact equality — the
wording is allowed to drift without breaking tests, but the numbers must
always be traceable back to the fixture.
"""
from __future__ import annotations

import httpx
import pytest

from gemma_weather.forecast_client import ForecastClient

from .fixtures import FAKE_OPEN_METEO_PAYLOAD


def _mock_client(payload: dict, status_code: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/forecast")
        return httpx.Response(status_code, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _fail_client(exc: Exception) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return httpx.Client(transport=httpx.MockTransport(handler))


def _primed() -> ForecastClient:
    client = ForecastClient(
        1.0, 2.0, http_client=_mock_client(FAKE_OPEN_METEO_PAYLOAD)
    )
    client.refresh()
    return client


def test_refresh_populates_cache_and_exposes_fetched_at():
    client = ForecastClient(
        latitude=1.0,
        longitude=2.0,
        http_client=_mock_client(FAKE_OPEN_METEO_PAYLOAD),
    )
    assert client.fetched_at is None

    client.refresh()

    assert client.fetched_at is not None


def test_current_conditions_sentence():
    client = _primed()
    out = client.get_current_conditions()
    assert isinstance(out, str)
    # 62.5 → "63 degrees" after rounding.
    assert "63 degrees" in out
    # weather_code 1 → "mostly clear".
    assert "mostly clear" in out
    assert "48 percent humidity" in out
    # wind_speed_10m 7.5 → rounds to 8 mph.
    assert "8 miles per hour" in out


def test_detailed_summary_today():
    client = _primed()
    out = client.get_detailed_summary()  # day_offset defaults to 0 → today
    assert isinstance(out, str)
    assert "today" in out
    # weather_code 1 → "mostly clear".
    assert "mostly clear" in out
    # high 70.1 → 70, low 50.1 → 50.
    assert "high of 70" in out
    assert "low of 50" in out
    assert "10 percent chance" in out
    # precipitation_sum is 0 for today → no "inches expected" clause.
    assert "inches expected" not in out
    # wind_speed_10m_max 12.1 → 12.
    assert "12 miles per hour" in out
    # sunrise 06:30 → "6:30 AM". sunset 19:45 → "7:45 PM".
    assert "6:30 AM" in out
    assert "7:45 PM" in out


def test_detailed_summary_with_precipitation_total():
    client = _primed()
    out = client.get_detailed_summary(day_offset=3)
    # day_offset 3, date 2026-04-20 is a Monday → phrase "Monday".
    assert "for Monday" in out
    # weather_code 80 → "rain showers".
    assert "rain showers" in out
    assert "high of 65" in out  # 65.4 → 65
    assert "low of 48" in out  # 48.4 → 48
    assert "85 percent chance" in out
    # precipitation_sum 0.2 → includes "inches expected" clause.
    assert "0.20 inches expected" in out


def test_detailed_summary_tomorrow_label():
    client = _primed()
    out = client.get_detailed_summary(day_offset=1)
    assert "tomorrow" in out
    # weather_code 61 → "light rain".
    assert "light rain" in out


def test_hourly_forecast_current_hour():
    client = _primed()
    out = client.get_hourly_forecast(0)
    assert out.startswith("This hour")
    assert "60 degrees" in out  # hourly[0] = 60.0
    assert "0 percent chance" in out
    assert "5 miles per hour" in out  # hourly wind_speed_10m[0] = 5.0


def test_hourly_forecast_future_hour_includes_clock_time():
    client = _primed()
    out = client.get_hourly_forecast(10)
    assert "In 10 hours" in out
    # hourly[10] = 61.0 → "61 degrees".
    assert "61 degrees" in out
    # 2026-04-17T10:00 → "10 AM".
    assert "10 AM" in out


def test_day_offset_out_of_range_raises():
    client = _primed()
    with pytest.raises(ValueError):
        client.get_detailed_summary(-1)
    with pytest.raises(ValueError):
        client.get_detailed_summary(7)
    with pytest.raises(ValueError):
        client.get_detailed_summary("tomorrow")  # type: ignore[arg-type]


def test_hour_offset_out_of_range_raises():
    client = _primed()
    with pytest.raises(ValueError):
        client.get_hourly_forecast(-1)
    with pytest.raises(ValueError):
        client.get_hourly_forecast(168)


def test_getter_before_refresh_raises():
    client = ForecastClient(
        1.0, 2.0, http_client=_mock_client(FAKE_OPEN_METEO_PAYLOAD)
    )
    with pytest.raises(RuntimeError):
        client.get_current_conditions()


def test_refresh_failure_preserves_previous_cache():
    ok = _mock_client(FAKE_OPEN_METEO_PAYLOAD)
    client = ForecastClient(1.0, 2.0, http_client=ok)
    client.refresh()
    first_fetched_at = client.fetched_at
    assert first_fetched_at is not None
    assert "63 degrees" in client.get_current_conditions()

    # Swap in a failing client and refresh — cache should survive.
    client._http = _fail_client(httpx.ConnectError("boom"))
    client.refresh()

    assert client.fetched_at == first_fetched_at
    assert "63 degrees" in client.get_current_conditions()


def test_refresh_on_http_500_preserves_cache():
    ok = _mock_client(FAKE_OPEN_METEO_PAYLOAD)
    client = ForecastClient(1.0, 2.0, http_client=ok)
    client.refresh()

    client._http = _mock_client({"error": "boom"}, status_code=500)
    client.refresh()

    assert "63 degrees" in client.get_current_conditions()
