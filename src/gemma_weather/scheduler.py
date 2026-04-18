"""APScheduler wiring for periodic forecast refresh.

Lives in the same process as the FastAPI app for the POC — both share the
in-memory :class:`ForecastClient` directly. See docs/01-architecture.md for
the rationale and the deferred multi-process path.
"""
from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler

from .forecast_client import ForecastClient

log = logging.getLogger(__name__)


def start_scheduler(
    client: ForecastClient, minutes: int = 15
) -> BackgroundScheduler:
    """Start a background scheduler that refreshes the client every N minutes.

    The cache is primed synchronously before the scheduler is returned, so
    callers can assume the first read will succeed (unless the initial fetch
    failed, in which case readers will see the "cache not yet populated"
    error until the next successful refresh).
    """
    sched = BackgroundScheduler()
    sched.add_job(client.refresh, "interval", minutes=minutes, id="refresh-forecast")
    sched.start()
    client.refresh()  # prime the cache synchronously
    log.info("scheduler started (every %d minutes)", minutes)
    return sched
