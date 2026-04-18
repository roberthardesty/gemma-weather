# Architecture

Shared design decisions and cross-cutting concerns. Component-specific details
live in their own docs.

## Process model

For the POC, everything runs in a **single Python process**:

- FastAPI/Uvicorn serves HTTP requests.
- An APScheduler background scheduler periodically calls
  `ForecastClient.refresh()`.
- The model is loaded once at startup and held in a module-level singleton.
- The `ForecastClient` instance is likewise a singleton shared by the scheduler
  and the request handler.

This matches the user's stated deployment: "a job scheduler service will
periodically run the function to refresh the forecast data in the cache and
then another service will call the functions that expose the cached data on
demand." In a single-process POC, those are two coroutines/threads sharing the
same object. Upgrading to truly separate services would require moving the
cache out of process (see *Future work*).

## Concurrency

- Request handlers are `async def`. Model inference is CPU/GPU-bound and
  synchronous; call it via `anyio.to_thread.run_sync` or `run_in_executor` so
  it doesn't block the event loop.
- The cache is updated by the scheduler and read by request handlers. Use a
  `threading.Lock` (or swap to `asyncio.Lock` if the refresh is made async).
  Writes are infrequent and small; reads are cheap; lock contention is a
  non-issue at POC scale.
- APScheduler's `BackgroundScheduler` runs jobs in its own thread pool — it
  does not block the FastAPI event loop.

## Data flow for one request

```
HTTP POST /infer { "forecast_text": "<nl>" }
  │
  ▼
FastAPI handler
  │ 1. validate request (Pydantic)
  ▼
Model.generate(prompt)                  ── returns raw text ──► parse function call
  │                                                               │
  │                                                               ▼
  │                                                    {"name": "...", "args": {...}}
  │                                                               │
  │                                                               ▼
  │                                                         dispatch(name, args)
  │                                                               │
  │                                                               ▼
  │                                                     ForecastClient.<method>(...)
  │                                                               │
  ▼                                                               ▼
{ "function": name, "arguments": args, "result": ... } ◄──────────┘
```

## Config

Minimal. A single `config.py` or `.env`:

| Key                       | Default                                    | Notes |
|---------------------------|--------------------------------------------|-------|
| `LATITUDE`                | `37.7749`                                  | Hardcoded location for POC. |
| `LONGITUDE`               | `-122.4194`                                |  |
| `REFRESH_INTERVAL_MINUTES`| `15`                                       | Open-Meteo updates hourly; 15 min is generous. |
| `MODEL_PATH`              | `training/adapters/v1`                     | Merged model dir or base + adapter. |
| `USE_STUB_MODEL`          | `false`                                    | Set true for dev before adapter is trained. |
| `OPEN_METEO_BASE_URL`     | `https://api.open-meteo.com/v1/forecast`   |  |
| `HTTP_TIMEOUT_SECONDS`    | `10`                                       |  |

## Function-call contract

One shared JSON shape flows from the model, through dispatch, to the response:

```json
{"name": "get_detailed_summary", "arguments": {"day_offset": 1}}
```

Rules:

- `name` must be one of the getter methods on `ForecastClient` (see doc 02).
- `arguments` keys must match the method's parameter names exactly.
- All argument values are JSON primitives.
- Anything outside this shape is a parse failure.

This contract is the seam between components 2 and 3. The dataset in component
2 is generated from this contract; the dispatch layer in component 3 enforces
it.

## Error handling

| Case                              | Behavior                                                        |
|-----------------------------------|-----------------------------------------------------------------|
| Cache empty (server just started) | Block briefly waiting for first refresh, or 503 with `retry`. |
| Open-Meteo request fails          | Scheduler logs + keeps last good data. Never clears the cache on error. |
| Model emits invalid JSON          | 422 with the raw model output in the response body (POC-friendly). |
| Model picks an unknown function   | 422, include valid function names in the error body.          |
| Function args fail validation     | 422 with Pydantic-style error detail.                          |
| Requested forecast field missing  | Function returns `None` / `null` — surfaced as `"result": null`. |

## Logging

- `logging.basicConfig(level=INFO)` with a one-line format.
- Log every refresh (start, success/failure, duration, next run time).
- Log every inference (input length, function called, latency).
- No PII; the forecast text is not user data at the POC stage but log it at
  DEBUG only to be safe.

## Testing strategy

- `test_forecast_client.py` — unit tests with `httpx` mock transport; no real
  network.
- `test_dispatch.py` — each function name + argument combination maps to the
  right method and returns the expected cached value.
- `test_server.py` — FastAPI `TestClient` with the **stub model** in place.
  Validates end-to-end request plumbing without loading the real weights.
- `training/eval.py` — held-out evaluation set, exact-match on function name
  and argument values.

## Future work (out of scope for the POC)

- Multiple locations — parameterize by lat/long or named region.
- Persistent cache / separate scheduler process — Redis or sqlite; decouples
  the scheduler from the inference server.
- Streaming model output.
- A lightweight router/classifier in front of the model to short-circuit
  non-weather questions.
- Model quantization (GGUF + llama.cpp) for CPU-only deployment.
