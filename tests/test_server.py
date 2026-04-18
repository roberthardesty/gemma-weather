"""Integration tests for the FastAPI app.

Uses :class:`fastapi.testclient.TestClient` with the stub model so the full
request path is exercised without loading real FunctionGemma weights.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gemma_weather import config
from gemma_weather.dispatch import dispatch
from gemma_weather.forecast_client import ForecastClient
from gemma_weather.model import (
    StubModel,
    generate_function_call,
    parse_function_call,
)
from gemma_weather.server import InferRequest

from .fixtures import FAKE_OPEN_METEO_PAYLOAD


def _mock_httpx_client(payload: dict) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _build_app(
    stub_reply: str | None = None,
    prime_cache: bool = True,
) -> tuple[FastAPI, StubModel, ForecastClient]:
    """Build a FastAPI app wired to a stub model and a mocked Open-Meteo.

    We mirror ``gemma_weather.server`` rather than importing its ``app`` so
    each test gets an isolated state and we don't start APScheduler in the
    test process.
    """
    forecast_client = ForecastClient(
        1.0, 2.0, http_client=_mock_httpx_client(FAKE_OPEN_METEO_PAYLOAD)
    )
    if prime_cache:
        forecast_client.refresh()

    stub = StubModel(
        reply=stub_reply
        if stub_reply is not None
        else "<start_function_call>call:get_current_conditions{}<end_function_call>"
    )

    import time as _time

    import anyio
    from fastapi import HTTPException

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = forecast_client
        app.state.model = stub
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        fetched = forecast_client.fetched_at
        return {
            "status": "ok",
            "cache_fetched_at": fetched.isoformat() if fetched else None,
        }

    @app.post("/infer")
    async def infer(req: InferRequest) -> dict[str, Any]:
        t0 = _time.perf_counter()
        raw = await anyio.to_thread.run_sync(
            generate_function_call, app.state.model, req.forecast_text
        )
        try:
            call = parse_function_call(raw)
        except ValueError as e:
            raise HTTPException(
                status_code=422, detail={"detail": str(e), "model_raw": raw}
            )
        try:
            result = dispatch(app.state.client, call["name"], call["arguments"])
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
                detail={"detail": f"bad arguments: {e}", "model_raw": raw},
            )
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail={"detail": str(e)})

        return {
            "function": call["name"],
            "arguments": call["arguments"],
            "result": result,
            "model_raw": raw,
            "latency_ms": int((_time.perf_counter() - t0) * 1000),
        }

    return app, stub, forecast_client


def test_healthz_reports_cache_timestamp():
    app, _stub, _client = _build_app()
    with TestClient(app) as c:
        r = c.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["cache_fetched_at"] is not None


def test_infer_happy_path_default_stub():
    app, _stub, _client = _build_app()
    with TestClient(app) as c:
        r = c.post("/infer", json={"forecast_text": "what's it like outside?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["function"] == "get_current_conditions"
    assert body["arguments"] == {}
    assert isinstance(body["result"], str)
    assert "63 degrees" in body["result"]
    assert "mostly clear" in body["result"]
    assert "<start_function_call>" in body["model_raw"]
    assert isinstance(body["latency_ms"], int)


def test_infer_detailed_summary_tomorrow():
    app, _stub, _client = _build_app(
        stub_reply="<start_function_call>call:get_detailed_summary{day_offset:1}<end_function_call>"
    )
    with TestClient(app) as c:
        r = c.post("/infer", json={"forecast_text": "what's the forecast for tomorrow?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["function"] == "get_detailed_summary"
    assert body["arguments"] == {"day_offset": 1}
    assert "tomorrow" in body["result"]
    # weather_code 61 → "light rain"; sunrise 06:30 → "6:30 AM".
    assert "light rain" in body["result"]
    assert "6:30 AM" in body["result"]


def test_infer_hourly():
    app, _stub, _client = _build_app(
        stub_reply="<start_function_call>call:get_hourly_forecast{hour_offset:3}<end_function_call>"
    )
    with TestClient(app) as c:
        r = c.post("/infer", json={"forecast_text": "what about in a few hours?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["function"] == "get_hourly_forecast"
    assert body["arguments"] == {"hour_offset": 3}
    assert "In 3 hours" in body["result"]


def test_infer_malformed_model_output_returns_422():
    app, _stub, _client = _build_app(stub_reply="not a call at all")
    with TestClient(app) as c:
        r = c.post("/infer", json={"forecast_text": "weather?"})
    assert r.status_code == 422
    body = r.json()
    assert "model_raw" in body["detail"]
    assert body["detail"]["model_raw"] == "not a call at all"


def test_infer_unknown_function_returns_422():
    app, _stub, _client = _build_app(
        stub_reply="<start_function_call>call:unsupported{}<end_function_call>"
    )
    with TestClient(app) as c:
        r = c.post("/infer", json={"forecast_text": "who won the game?"})
    assert r.status_code == 422
    body = r.json()
    assert "unsupported" in body["detail"]["detail"]


def test_infer_bad_arguments_returns_422():
    app, _stub, _client = _build_app(
        stub_reply="<start_function_call>call:get_detailed_summary{days_from_now:1}<end_function_call>"
    )
    with TestClient(app) as c:
        r = c.post("/infer", json={"forecast_text": "tomorrow?"})
    assert r.status_code == 422
    body = r.json()
    assert "bad arguments" in body["detail"]["detail"]


def test_infer_empty_cache_returns_503():
    app, _stub, _client = _build_app(prime_cache=False)
    with TestClient(app) as c:
        r = c.post("/infer", json={"forecast_text": "anything"})
    assert r.status_code == 503


@pytest.mark.parametrize(
    "body",
    [
        {},  # missing forecast_text
        {"forecast_text": ""},  # too short
        {"forecast_text": "x" * 501},  # too long
    ],
)
def test_infer_rejects_invalid_payload(body):
    app, _stub, _client = _build_app()
    with TestClient(app) as c:
        r = c.post("/infer", json=body)
    assert r.status_code == 422


def test_config_defaults_are_sane():
    assert 0 < config.REFRESH_INTERVAL_MINUTES <= 60
    assert config.OPEN_METEO_BASE_URL.startswith("https://")
