"""Shared test fixtures.

``FAKE_OPEN_METEO_PAYLOAD`` matches the shape Open-Meteo actually returns for
the request the ForecastClient makes, but with deterministic values so
assertions are unambiguous.
"""
from __future__ import annotations

from typing import Any


def _days(values: list) -> list:
    assert len(values) == 7
    return values


def _hours(fill: float, n: int = 168) -> list[float]:
    return [round(fill + i * 0.1, 2) for i in range(n)]


FAKE_OPEN_METEO_PAYLOAD: dict[str, Any] = {
    "latitude": 37.77,
    "longitude": -122.42,
    "timezone": "America/Los_Angeles",
    "current": {
        "time": "2026-04-17T15:00",
        "temperature_2m": 62.5,
        "relative_humidity_2m": 48,
        "precipitation": 0.0,
        "wind_speed_10m": 7.5,
        "weather_code": 1,
    },
    "hourly": {
        "time": [f"2026-04-17T{h:02d}:00" for h in range(24)]
        + [f"d{h}" for h in range(24, 168)],
        "temperature_2m": _hours(60.0),
        "precipitation_probability": [i % 100 for i in range(168)],
        "wind_speed_10m": _hours(5.0),
    },
    "daily": {
        "time": [f"2026-04-{17 + i:02d}" for i in range(7)],
        "temperature_2m_max": _days([70.1, 68.2, 72.3, 65.4, 80.5, 78.6, 74.7]),
        "temperature_2m_min": _days([50.1, 49.2, 52.3, 48.4, 58.5, 57.6, 55.7]),
        "precipitation_sum": _days([0.0, 0.1, 0.0, 0.2, 0.0, 0.0, 0.0]),
        "precipitation_probability_max": _days([10, 70, 5, 85, 0, 5, 15]),
        "wind_speed_10m_max": _days([12.1, 9.2, 14.3, 20.4, 8.5, 7.6, 11.7]),
        "weather_code": _days([1, 61, 2, 80, 0, 1, 3]),
        "sunrise": _days(
            [f"2026-04-{17 + i:02d}T06:30" for i in range(7)]
        ),
        "sunset": _days(
            [f"2026-04-{17 + i:02d}T19:45" for i in range(7)]
        ),
    },
}
