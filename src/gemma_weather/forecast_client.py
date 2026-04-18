"""Open-Meteo forecast client with an in-memory cache.

This is the "Component 1" class described in docs/02. The public getter methods
on :class:`ForecastClient` are the tool surface FunctionGemma will be fine-tuned
against.

**Voice-assistant shape.** Every getter returns a single natural-language
string. The server is intended to sit behind a voice assistant, and a flat
dict would just force the caller to re-stringify it. Returning finished
sentences means the downstream speech layer can read the response verbatim.

Thread safety: designed for one writer (the scheduler) and many readers (HTTP
handlers). A single ``threading.Lock`` guards cache swaps so readers never see
a half-updated cache.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

log = logging.getLogger(__name__)


@dataclass
class CachedForecast:
    fetched_at: datetime
    payload: dict[str, Any]  # raw Open-Meteo response body


# ── small formatting helpers ─────────────────────────────────────────────────

# WMO weather codes → human-readable phrase. Mapped from
# https://open-meteo.com/en/docs (WMO 4677). Unknown codes fall back to a
# generic phrase so the getters never fail on unfamiliar output.
_WEATHER_CODES: dict[int, str] = {
    0: "clear skies",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "rain showers",
    81: "heavy rain showers",
    82: "violent rain showers",
    85: "snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with light hail",
    99: "thunderstorms with hail",
}


def _describe_weather_code(code: int | None) -> str:
    if code is None:
        return "mixed conditions"
    return _WEATHER_CODES.get(int(code), "mixed conditions")


_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _day_phrase(day_offset: int, iso_date: str) -> str:
    """Render a day_offset as the kind of phrase a voice assistant would use.

    0 -> "today", 1 -> "tomorrow", 2..6 -> weekday name parsed from the
    forecast's date field (falls back to "in N days" if the date can't be
    parsed — Open-Meteo always returns ISO dates, but we stay defensive).

    Returns a noun phrase that reads naturally after "for " in the detailed
    summary template — e.g. "today", "tomorrow", "Monday", "in 4 days". The
    weekday form deliberately omits a leading "on" so "The forecast for
    Monday" reads correctly; callers that want "on Monday" can prepend it
    themselves.
    """
    if day_offset == 0:
        return "today"
    if day_offset == 1:
        return "tomorrow"
    try:
        dt = datetime.fromisoformat(iso_date)
        return _WEEKDAYS[dt.weekday()]
    except (ValueError, TypeError):
        return f"in {day_offset} days"


def _fmt_time(iso: str) -> str:
    """Render an ISO timestamp as e.g. "6:30 AM" for speech."""
    try:
        dt = datetime.fromisoformat(iso)
    except (ValueError, TypeError):
        return iso
    hour = dt.hour % 12 or 12
    suffix = "AM" if dt.hour < 12 else "PM"
    if dt.minute:
        return f"{hour}:{dt.minute:02d} {suffix}"
    return f"{hour} {suffix}"


def _round(x: float | int) -> int:
    """Round half-up to an int.

    Python's builtin ``round`` uses banker's rounding (``round(62.5) == 62``),
    which feels off for a weather voice assistant — users expect 62.5 to
    surface as 63, not 62. We always round away from zero on a .5 so the
    spoken number matches naive expectation.
    """
    v = float(x)
    if v >= 0:
        return int(v + 0.5)
    return -int(-v + 0.5)


# ── main class ───────────────────────────────────────────────────────────────


class ForecastClient:
    """Fetches Open-Meteo forecasts and exposes cached getter methods."""

    def __init__(
        self,
        latitude: float,
        longitude: float,
        base_url: str = "https://api.open-meteo.com/v1/forecast",
        timeout_seconds: float = 10.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._lat = latitude
        self._lon = longitude
        self._base_url = base_url
        self._timeout = timeout_seconds
        self._http = http_client  # optional injected client (useful for tests)
        self._lock = threading.Lock()
        self._cache: CachedForecast | None = None

    # ── scheduler-facing ──────────────────────────────────────────────────

    def refresh(self) -> None:
        """Fetch a fresh forecast and atomically swap it into the cache.

        Network failures are logged; the existing cache is preserved. This
        function never raises.
        """
        try:
            payload = self._fetch()
        except Exception:  # pragma: no cover - exercised via tests with mock
            log.exception("forecast refresh failed; keeping previous cache")
            return
        with self._lock:
            self._cache = CachedForecast(datetime.utcnow(), payload)
        log.info("forecast cache refreshed")

    def _fetch(self) -> dict[str, Any]:
        params = {
            "latitude": self._lat,
            "longitude": self._lon,
            "current": (
                "temperature_2m,relative_humidity_2m,precipitation,"
                "wind_speed_10m,weather_code"
            ),
            "hourly": (
                "temperature_2m,precipitation_probability,wind_speed_10m"
            ),
            "daily": (
                "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                "precipitation_probability_max,wind_speed_10m_max,"
                "weather_code,sunrise,sunset"
            ),
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
            "timezone": "auto",
            "forecast_days": 7,
        }
        if self._http is not None:
            r = self._http.get(self._base_url, params=params, timeout=self._timeout)
        else:
            r = httpx.get(self._base_url, params=params, timeout=self._timeout)
        r.raise_for_status()
        return r.json()

    @property
    def fetched_at(self) -> datetime | None:
        with self._lock:
            return self._cache.fetched_at if self._cache else None

    # ── reader helpers ────────────────────────────────────────────────────

    def _require_cache(self) -> CachedForecast:
        with self._lock:
            if self._cache is None:
                raise RuntimeError("forecast cache not yet populated")
            return self._cache

    @staticmethod
    def _daily_index(day_offset: int) -> int:
        if not isinstance(day_offset, int) or isinstance(day_offset, bool):
            raise ValueError("day_offset must be an int")
        if not 0 <= day_offset <= 6:
            raise ValueError("day_offset must be between 0 and 6")
        return day_offset

    @staticmethod
    def _hourly_index(hour_offset: int) -> int:
        if not isinstance(hour_offset, int) or isinstance(hour_offset, bool):
            raise ValueError("hour_offset must be an int")
        if not 0 <= hour_offset <= 167:
            raise ValueError("hour_offset must be between 0 and 167")
        return hour_offset

    # ── getters — the model's tool surface ────────────────────────────────

    def get_current_conditions(self) -> str:
        """Describe outdoor conditions right now as a spoken sentence."""
        current = self._require_cache().payload["current"]
        temp = _round(current["temperature_2m"])
        humidity = _round(current["relative_humidity_2m"])
        wind = _round(current["wind_speed_10m"])
        sky = _describe_weather_code(current.get("weather_code"))
        precip = float(current.get("precipitation", 0) or 0)

        sentence = (
            f"It's currently {temp} degrees with {sky}, "
            f"{humidity} percent humidity, and winds around {wind} miles per hour."
        )
        if precip > 0:
            sentence += f" Precipitation is falling at {precip:.2f} inches per hour."
        return sentence

    def get_detailed_summary(self, day_offset: int = 0) -> str:
        """Describe a full daily forecast as a spoken sentence.

        Covers the high and low temperature, chance of precipitation and
        expected total, max wind speed, overall sky conditions, and sunrise
        and sunset times.

        Args:
            day_offset: Days from today. 0 is today, 1 is tomorrow, up to 6.
        """
        i = self._daily_index(day_offset)
        daily = self._require_cache().payload["daily"]
        date = daily["time"][i]
        day = _day_phrase(day_offset, date)
        hi = _round(daily["temperature_2m_max"][i])
        lo = _round(daily["temperature_2m_min"][i])
        pop = int(daily["precipitation_probability_max"][i])
        precip_in = float(daily["precipitation_sum"][i])
        wind = _round(daily["wind_speed_10m_max"][i])
        sky = _describe_weather_code(daily["weather_code"][i])
        sunrise = _fmt_time(daily["sunrise"][i])
        sunset = _fmt_time(daily["sunset"][i])

        if precip_in > 0:
            precip_clause = (
                f"with a {pop} percent chance of precipitation and around "
                f"{precip_in:.2f} inches expected"
            )
        else:
            precip_clause = f"with a {pop} percent chance of precipitation"

        return (
            f"The forecast for {day} is {sky} with a high of {hi} and a low "
            f"of {lo} degrees, {precip_clause}. Winds will gust up to {wind} "
            f"miles per hour. The sun rises at {sunrise} and sets at {sunset}."
        )

    def get_hourly_forecast(self, hour_offset: int) -> str:
        """Describe the forecast at a specific hour offset from now.

        Covers temperature, chance of precipitation, and wind speed for that
        hour.

        Args:
            hour_offset: Hours from the current hour. Between 0 and 167.
        """
        i = self._hourly_index(hour_offset)
        hourly = self._require_cache().payload["hourly"]
        when = _fmt_time(hourly["time"][i])
        temp = _round(hourly["temperature_2m"][i])
        pop = int(hourly["precipitation_probability"][i])
        wind = _round(hourly["wind_speed_10m"][i])

        if hour_offset == 0:
            lead = "This hour"
        elif hour_offset == 1:
            lead = "In about an hour"
        else:
            lead = f"In {hour_offset} hours, around {when},"

        return (
            f"{lead} the temperature will be {temp} degrees with a {pop} "
            f"percent chance of precipitation and winds near {wind} miles per hour."
        )


# Canonical list of callable getter names. Single source of truth shared by
# training/ and src/gemma_weather/ — dispatch + tool schemas + tests all
# derive from this.
TOOL_METHOD_NAMES: tuple[str, ...] = (
    "get_current_conditions",
    "get_detailed_summary",
    "get_hourly_forecast",
)
