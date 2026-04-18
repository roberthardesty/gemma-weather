# gemma-weather

A proof-of-concept that turns natural-language weather questions into structured
function calls against cached forecast data from
[Open-Meteo](https://open-meteo.com/). The function-calling behavior is provided
by [FunctionGemma](https://ai.google.dev/gemma/docs/functiongemma)
(`google/functiongemma-270m-it`), fine-tuned via full SFT on our weather tool
surface.

## Goals

- Demonstrate that a small, locally-runnable Gemma model can be fine-tuned to
  reliably emit function calls against a fixed, domain-specific tool surface.
- Keep the weather data layer dead-simple: a single Python class with an
  in-memory cache, refreshed on a schedule, exposing a handful of getter
  functions.
- Expose the whole thing behind one HTTP endpoint that takes a user's question
  and returns structured data.

## Non-goals (explicit scope cuts for the POC)

- No multi-location support — one hardcoded lat/long is fine for v1.
- No persistence — cache is in-process memory; restarts drop the cache.
- No auth, rate limiting, or multi-tenant concerns.
- No production-grade observability. `print`/`logging` is sufficient.
- Not optimizing model inference latency or serving throughput.

## Architecture at a glance

```
          ┌────────────────────────────────────────────────────────┐
          │                   FastAPI process                      │
          │                                                        │
 HTTP     │   POST /infer ─────────► Inference handler             │
 client ──┼──►  { forecast_text }        │                         │
          │                              ▼                         │
          │                      FunctionGemma (LoRA)              │
          │                              │                         │
          │                              ▼ parsed function call    │
          │                      ForecastClient  ◄── getters       │
          │                        in-memory cache                 │
          │                              ▲                         │
          │                              │ refresh every N min     │
          │                      Background scheduler              │
          │                              │                         │
          └──────────────────────────────┼─────────────────────────┘
                                         ▼
                                  Open-Meteo API
```

For the POC, the scheduler and HTTP server live in the **same process** so they
can share the in-memory cache directly. Splitting them into separate services
would require an external cache (Redis, etc.) — deferred.

## Components

Each has its own design doc under `docs/`:

1. **[Forecast client & cache](docs/02-forecast-client.md)** — `ForecastClient`
   Python class. Wraps Open-Meteo, holds the forecast in memory, exposes the
   getter functions that become the model's tool surface.
2. **[FunctionGemma fine-tuning](docs/03-fine-tune-function-gemma.md)** — LoRA
   fine-tune via Unsloth on a synthetic dataset mapping natural-language weather
   questions to function calls against the getters defined in (1).
3. **[Inference HTTP server](docs/04-inference-server.md)** — FastAPI app with
   `POST /infer`. Loads the fine-tuned model, routes text → function call →
   cache lookup → JSON response.

Shared architecture and cross-cutting concerns live in
**[docs/01-architecture.md](docs/01-architecture.md)**.

## Tech stack

| Area                | Choice                              |
|---------------------|-------------------------------------|
| Language            | Python 3.11+                        |
| HTTP framework      | FastAPI + Uvicorn                   |
| HTTP client         | `httpx` (sync, for simplicity)      |
| Scheduler           | APScheduler (background, in-process)|
| Model base          | `google/functiongemma-270m-it` (Gemma 3 270M) |
| Fine-tuning         | Full SFT via `trl.SFTTrainer`       |
| Inference runtime   | `transformers` (`AutoProcessor` + `AutoModelForCausalLM`) |
| Dependency mgmt     | `uv` or `pip` + `requirements.txt`  |
| Testing             | `pytest`                            |

## Proposed repo layout

```
gemma-weather/
├── README.md
├── docs/
│   ├── 01-architecture.md
│   ├── 02-forecast-client.md
│   ├── 03-fine-tune-function-gemma.md
│   └── 04-inference-server.md
├── pyproject.toml            # or requirements.txt
├── src/
│   └── gemma_weather/
│       ├── __init__.py
│       ├── forecast_client.py
│       ├── scheduler.py
│       ├── model.py          # model load + generate + function-call parse
│       ├── dispatch.py       # function name → ForecastClient method
│       └── server.py         # FastAPI app
├── training/
│   ├── generate_dataset.py   # synthesize NL ↔ function-call pairs
│   ├── dataset/              # generated JSONL
│   ├── train.py              # Unsloth LoRA training script
│   ├── eval.py               # exact-match eval harness
│   └── adapters/             # output LoRA adapters
└── tests/
    ├── test_forecast_client.py
    ├── test_dispatch.py
    └── test_server.py
```

## Build order (suggested)

1. Component 1 (forecast client) — standalone, testable without the model.
2. Dataset design for Component 2 — derives directly from Component 1's getter
   signatures.
3. Component 3 (HTTP server) wired up with a **stub model** that returns a
   hardcoded function call. This lets the whole system run end-to-end before
   training finishes.
4. Component 2 (fine-tuning) — swap the stub for the real adapter once it
   evaluates above the target threshold.

Doing (3) before (2) is deliberate: it keeps the model training off the critical
path and gives a clear target (the function-call JSON format) for the dataset
generator.
