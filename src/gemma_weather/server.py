"""FastAPI app exposing POST /infer and GET /healthz.

Shape and error handling follow ``docs/04-inference-server.md``.
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import anyio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .dispatch import dispatch
from .forecast_client import ForecastClient
from .model import (
    Model,
    StubModel,
    generate_function_call,
    load_model,
    parse_function_call,
)
from .scheduler import start_scheduler

log = logging.getLogger(__name__)


class InferRequest(BaseModel):
    forecast_text: str = Field(min_length=1, max_length=500)


def _build_model(tools_loader) -> Model:
    """Instantiate the configured model, with a lazy tools build."""
    if config.USE_STUB_MODEL:
        return StubModel()
    tools = tools_loader()
    return load_model(config.MODEL_PATH, tools)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tools are only needed on the real-model path; build lazily so the
    # stub path doesn't require transformers.
    def _tools_loader() -> list[dict[str, Any]]:
        from .tools import build_tools

        return build_tools()

    app.state.client = ForecastClient(
        latitude=config.LATITUDE,
        longitude=config.LONGITUDE,
        base_url=config.OPEN_METEO_BASE_URL,
        timeout_seconds=config.HTTP_TIMEOUT_SECONDS,
    )
    app.state.scheduler = start_scheduler(
        app.state.client, minutes=config.REFRESH_INTERVAL_MINUTES
    )
    app.state.model = _build_model(_tools_loader)
    try:
        yield
    finally:
        app.state.scheduler.shutdown(wait=False)


app = FastAPI(lifespan=lifespan, title="gemma-weather", version="0.1.0")


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    client: ForecastClient = app.state.client
    fetched = client.fetched_at
    return {
        "status": "ok",
        "cache_fetched_at": fetched.isoformat() if fetched else None,
    }


@app.post("/infer")
async def infer(req: InferRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    client: ForecastClient = app.state.client
    model: Model = app.state.model

    # Inference is blocking (CPU/GPU-bound); offload so we don't stall the
    # event loop.
    raw = await anyio.to_thread.run_sync(
        generate_function_call, model, req.forecast_text
    )

    try:
        call = parse_function_call(raw)
    except ValueError as e:
        raise HTTPException(
            status_code=422, detail={"detail": str(e), "model_raw": raw}
        )

    try:
        result = dispatch(client, call["name"], call["arguments"])
    except KeyError as e:
        raise HTTPException(
            status_code=422,
            detail={
                "detail": f"unknown function {e.args[0]!r}",
                "model_raw": raw,
            },
        )
    except TypeError as e:
        raise HTTPException(
            status_code=422,
            detail={
                "detail": f"bad arguments: {e}",
                "model_raw": raw,
            },
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail={"detail": str(e)})

    return {
        "function": call["name"],
        "arguments": call["arguments"],
        "result": result,
        "model_raw": raw,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }
