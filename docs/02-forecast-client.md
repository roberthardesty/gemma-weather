# Component 1 — Forecast client & in-memory cache

A single Python class that:

1. Calls the Open-Meteo forecast API.
2. Caches the response in memory.
3. Exposes a set of small, well-typed getter functions over the cached data.

The getter functions *are* the tool surface the model will be fine-tuned
against. Their signatures should be stable before dataset generation begins
(Component 2).

**Design note — bundle, don't split.** A first pass exposed one getter per
Open-Meteo field (`get_max_temperature`, `get_precipitation_probability`,
`get_sunrise`, …). That forced the model to memorize which narrow getter
answers which phrasing, which is a poor use of the learning signal when a
typical question ("what's the weather tomorrow?") wants a handful of fields
at once.

**Voice-friendly strings, not dicts.** The POC feeds a voice assistant, so
every getter returns a single pre-formatted natural-language sentence. A
flat dict would just force the caller to re-stringify it; returning finished
sentences lets the speech layer read the response verbatim. v1 ships **three
getters returning strings** — the model only has to pick the right *scope*,
not the right column, and the template logic stays server-side where it can
evolve without retraining.

## Open-Meteo request shape

Endpoint: `GET https://api.open-meteo.com/v1/forecast`

Parameters used for the POC:

| Param               | Value                                              |
|---------------------|----------------------------------------------------|
| `latitude`          | configured                                         |
| `longitude`         | configured                                         |
| `current`           | `temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code` |
| `hourly`            | `temperature_2m,precipitation_probability,wind_speed_10m` |
| `daily`             | `temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max,weather_code,sunrise,sunset` |
| `temperature_unit`  | `fahrenheit` (flip via config if desired)          |
| `wind_speed_unit`   | `mph`                                              |
| `precipitation_unit`| `inch`                                             |
| `timezone`          | `auto`                                             |
| `forecast_days`     | `7`                                                |

No API key is required. No auth headers.

## Class sketch

```python
# src/gemma_weather/forecast_client.py
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import httpx

log = logging.getLogger(__name__)


@dataclass
class CachedForecast:
    fetched_at: datetime
    payload: dict[str, Any]  # raw Open-Meteo response


class ForecastClient:
    """Fetches Open-Meteo forecasts and exposes cached getters.

    Thread-safe for the POC pattern of one writer (scheduler) and many
    readers (HTTP handlers).
    """

    def __init__(
        self,
        latitude: float,
        longitude: float,
        base_url: str = "https://api.open-meteo.com/v1/forecast",
        timeout_seconds: float = 10.0,
    ) -> None:
        self._lat = latitude
        self._lon = longitude
        self._base_url = base_url
        self._timeout = timeout_seconds
        self._lock = threading.Lock()
        self._cache: CachedForecast | None = None

    # ── scheduler-facing ────────────────────────────────────────────────

    def refresh(self) -> None:
        """Fetch a fresh forecast and atomically swap it into the cache.

        Failures are logged; the existing cache is preserved.
        """
        try:
            payload = self._fetch()
        except Exception:
            log.exception("forecast refresh failed; keeping previous cache")
            return
        with self._lock:
            self._cache = CachedForecast(datetime.utcnow(), payload)
        log.info("forecast cache refreshed")

    def _fetch(self) -> dict[str, Any]:
        params = {
            "latitude": self._lat,
            "longitude": self._lon,
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
            "hourly": "temperature_2m,precipitation_probability,wind_speed_10m",
            "daily": (
                "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                "precipitation_probability_max,wind_speed_10m_max,weather_code,"
                "sunrise,sunset"
            ),
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
            "timezone": "auto",
            "forecast_days": 7,
        }
        r = httpx.get(self._base_url, params=params, timeout=self._timeout)
        r.raise_for_status()
        return r.json()

    # ── reader helpers ──────────────────────────────────────────────────

    def _require_cache(self) -> CachedForecast:
        with self._lock:
            if self._cache is None:
                raise RuntimeError("forecast cache not yet populated")
            return self._cache

    def _daily_index(self, day_offset: int) -> int:
        if not 0 <= day_offset <= 6:
            raise ValueError("day_offset must be between 0 and 6")
        return day_offset

    # ── getters — the model's tool surface ──────────────────────────────

    def get_current_conditions(self) -> str:
        """Describe outdoor conditions right now as a spoken sentence."""
        ...

    def get_detailed_summary(self, day_offset: int = 0) -> str:
        """Full daily forecast sentence: high/low, precip, wind, sun, sky."""
        ...

    def get_hourly_forecast(self, hour_offset: int) -> str:
        """One-sentence forecast at an hour offset from now (0..167)."""
        ...
```

Each sentence is assembled from small helpers (`_describe_weather_code` for
WMO code → phrase, `_day_phrase` for `day_offset` → "today"/"tomorrow"/
weekday name, `_fmt_time` for ISO → "6:30 AM"). Example outputs:

```
get_current_conditions()
  → "It's currently 63 degrees with mostly clear, 48 percent humidity,
     and winds around 8 miles per hour."

get_detailed_summary(day_offset=3)
  → "The forecast for Monday is rain showers with a high of 65 and a
     low of 48 degrees, with a 85 percent chance of precipitation and
     around 0.20 inches expected. Winds will gust up to 20 miles per
     hour. The sun rises at 6:30 AM and sets at 7:45 PM."

get_hourly_forecast(hour_offset=3)
  → "In 3 hours, around 6 PM, the temperature will be 59 degrees with a
     20 percent chance of precipitation and winds near 7 miles per hour."
```

## Public tool surface (the contract Component 2 trains against)

| Function name           | Args                        | Returns |
|-------------------------|-----------------------------|---------|
| `get_current_conditions`| —                           | `str` — single sentence describing current conditions |
| `get_detailed_summary`  | `day_offset: int (0–6)`     | `str` — single sentence (or two) describing the forecast for that day |
| `get_hourly_forecast`   | `hour_offset: int (0–167)`  | `str` — single sentence describing the forecast at that hour |

Scope-picking guidance baked into the training data:

- "right now" / "outside" phrasing → **`get_current_conditions`**.
- Any question about a whole day ("high tomorrow?", "rain on Friday?",
  "what's the forecast Saturday?") → **`get_detailed_summary`**. It's the
  only daily getter, so it's the answer to anything day-scoped.
- Explicit hour offset ("in 3 hours", "at 8pm") → **`get_hourly_forecast`**.

Keep this list short for the POC. Three broad getters is enough to cover the
forecast-question space; adding narrower tools later is cheap, whereas
shipping a shelf of narrow ones up front drowns the dataset.

## Day-offset convention

`0 = today`, `1 = tomorrow`, `2` is the day after tomorrow, and so on. The
dataset generator (Component 2) must translate phrases like "Friday",
"this weekend", or "next Tuesday" into an integer offset *relative to the
query's generation date*. Because the real request date at inference time
won't match the training date, the model should learn to emit relative offsets
based on explicit phrases ("tomorrow" → 1, "today" → 0) and leave
less-anchored phrases ("Friday") to be answered at a fixed offset the dataset
specifies per-example. This is a known limitation worth calling out — the
alternative is to inject "today is YYYY-MM-DD" into the prompt at inference
and train the model to reason from there.

**Decision for v1:** inject the current date into the system prompt at
inference time, and generate training data with matching "today is …"
prefixes. Cheaper than teaching the model a date calculator.

## Scheduler integration

The client doesn't own the schedule. A small scheduler module in
`src/gemma_weather/scheduler.py` wires APScheduler to
`ForecastClient.refresh`:

```python
from apscheduler.schedulers.background import BackgroundScheduler

def start_scheduler(client: ForecastClient, minutes: int = 15) -> BackgroundScheduler:
    sched = BackgroundScheduler()
    sched.add_job(client.refresh, "interval", minutes=minutes, next_run_time=None)
    sched.start()
    client.refresh()  # prime the cache synchronously on startup
    return sched
```

## Tests

Use `httpx.MockTransport` to return a saved Open-Meteo payload fixture.

- `refresh()` populates the cache.
- `refresh()` on network failure preserves the prior cache.
- Each getter returns the correct value from the fixture.
- `day_offset` and `hour_offset` boundaries raise `ValueError`.
- Getters before first refresh raise a clear error.

## Acceptance criteria

- Class instantiable with lat/long; no global state.
- All 3 getters implemented and tested against a saved fixture; each returns
  a natural-language string.
- `refresh()` is idempotent and atomic — readers never see a half-updated cache.
- Docstring / typing good enough to serve as the source-of-truth schema for
  dataset generation in Component 2.
