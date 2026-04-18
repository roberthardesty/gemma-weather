# Component 3 — Inference HTTP server

A FastAPI app exposing a single endpoint. Receives natural-language weather
questions, runs the fine-tuned model, dispatches the resulting function call
against the cached forecast, and returns structured JSON.

## Endpoint

### `POST /infer`

**Request body:**

```json
{ "forecast_text": "Is it going to rain tomorrow?" }
```

> Naming note: `forecast_text` is the field name you specified. It describes
> the user's natural-language input (not the forecast itself). Consider
> renaming to `query` or `question` in a later revision; keeping it as
> `forecast_text` for v1 to match the spec.

**Pydantic model:**

```python
from pydantic import BaseModel, Field

class InferRequest(BaseModel):
    forecast_text: str = Field(min_length=1, max_length=500)
```

**Success response (200):**

```json
{
  "function": "get_detailed_summary",
  "arguments": {"day_offset": 1},
  "result": "The forecast for tomorrow is light rain with a high of 68 and a low of 49 degrees, with a 70 percent chance of precipitation and around 0.10 inches expected. Winds will gust up to 9 miles per hour. The sun rises at 6:30 AM and sets at 7:45 PM.",
  "model_raw": "<start_function_call>call:get_detailed_summary{day_offset:1}<end_function_call>",
  "latency_ms": 412
}
```

`result` is always a string — the three getters in
[docs/02](02-forecast-client.md) each return a finished natural-language
sentence so the voice-assistant layer can speak it verbatim.

`model_raw` is FunctionGemma's on-wire tool-call format (see
[docs/00-functiongemma-reference.md](00-functiongemma-reference.md) §8, §11) —
not JSON. Keep it in the response body as an escape hatch for debugging
malformed outputs.

**Error response (422 — invalid model output or unsupported question):**

```json
{
  "detail": "model emitted unsupported function 'unsupported'",
  "model_raw": "<start_function_call>call:unsupported{}<end_function_call>"
}
```

**Error response (503 — cache not ready):**

```json
{ "detail": "forecast cache not yet populated; retry shortly" }
```

### `GET /healthz`

Returns `{"status": "ok", "cache_fetched_at": "<iso>"}`. Useful for smoke tests.

## App layout

```python
# src/gemma_weather/server.py
from contextlib import asynccontextmanager
import logging, time

import anyio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .forecast_client import ForecastClient
from .scheduler import start_scheduler
from .model import load_model, generate_function_call, parse_function_call, StubModel
from .dispatch import dispatch
from . import config

log = logging.getLogger(__name__)


class InferRequest(BaseModel):
    forecast_text: str = Field(min_length=1, max_length=500)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Single shared client + scheduler + model for the process lifetime.
    app.state.client = ForecastClient(config.LATITUDE, config.LONGITUDE)
    app.state.scheduler = start_scheduler(
        app.state.client, minutes=config.REFRESH_INTERVAL_MINUTES
    )
    app.state.model = (
        StubModel() if config.USE_STUB_MODEL else load_model(config.MODEL_PATH)
    )
    try:
        yield
    finally:
        app.state.scheduler.shutdown(wait=False)


app = FastAPI(lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    client: ForecastClient = app.state.client
    fetched = client._cache.fetched_at.isoformat() if client._cache else None
    return {"status": "ok", "cache_fetched_at": fetched}


@app.post("/infer")
async def infer(req: InferRequest):
    t0 = time.perf_counter()
    model = app.state.model

    # Model inference is blocking; offload so we don't stall the event loop.
    raw = await anyio.to_thread.run_sync(
        generate_function_call, model, req.forecast_text
    )

    try:
        call = parse_function_call(raw)
    except ValueError as e:
        raise HTTPException(422, {"detail": str(e), "model_raw": raw})

    try:
        result = dispatch(app.state.client, call["name"], call["arguments"])
    except KeyError as e:
        raise HTTPException(422, {"detail": f"unknown function {e}", "model_raw": raw})
    except TypeError as e:
        raise HTTPException(422, {"detail": f"bad arguments: {e}", "model_raw": raw})
    except RuntimeError as e:  # cache not primed
        raise HTTPException(503, {"detail": str(e)})

    return {
        "function": call["name"],
        "arguments": call["arguments"],
        "result": result,
        "model_raw": raw,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }
```

## Model wrapper

The wrapper follows FunctionGemma's official inference path (see
[docs/00-functiongemma-reference.md](00-functiongemma-reference.md) §10):
`AutoProcessor` + `apply_chat_template(tools=…)`, the required trigger phrase
in the `developer` turn, a date prefix in the `user` turn to match training
(see docs/03 §Date handling), and a parser for FunctionGemma's on-wire
tool-call format (not JSON).

```python
# src/gemma_weather/model.py
from __future__ import annotations

import re
from datetime import date
from typing import Any, Protocol

from transformers import AutoProcessor, AutoModelForCausalLM

# Required first sentence of the developer turn — see reference §7.
TRIGGER_PHRASE = (
    "You are a model that can do function calling with the following functions"
)


class Model(Protocol):
    def generate(self, user_text: str) -> str: ...


class TransformersModel:
    def __init__(self, model_path: str, tools: list[dict]):
        self.processor = AutoProcessor.from_pretrained(model_path, device_map="auto")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype="auto", device_map="auto"
        )
        self.tools = tools

    def generate(self, user_text: str) -> str:
        # Prepend today's date; matches the training prefix convention.
        dated_user = f"Today is {date.today().isoformat()}. {user_text}"

        messages = [
            {"role": "developer", "content": TRIGGER_PHRASE},
            {"role": "user", "content": dated_user},
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tools=self.tools,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,  # greedy — tool calls should be reproducible
            pad_token_id=self.processor.eos_token_id,
        )

        # skip_special_tokens=True strips turn/BOS tokens but leaves the
        # function-call tokens (<start_function_call> etc.) in place —
        # that's the string we want to parse.
        return self.processor.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()


class StubModel:
    """Dev shim — returns a fixed FunctionGemma-formatted call."""
    def generate(self, user_text: str) -> str:
        return "<start_function_call>call:get_current_conditions{}<end_function_call>"


def load_model(path: str, tools: list[dict]) -> Model:
    return TransformersModel(path, tools)


def generate_function_call(model: Model, user_text: str) -> str:
    return model.generate(user_text)


# ── On-wire parser for FunctionGemma tool calls ────────────────────────
#
# Format (reference §11):
#   <start_function_call>call:NAME{k:v,k2:<escape>string<escape>,...}<end_function_call>
# Values are either bare literals (ints, bools) or strings wrapped in
# <escape>…<escape>. Multiple calls can appear; we take the first one and
# treat extras as a training drift — flagged but non-fatal for v1.

_CALL_RE = re.compile(
    r"<start_function_call>call:(?P<name>[a-zA-Z_][a-zA-Z0-9_]*)"
    r"\{(?P<body>.*?)\}<end_function_call>",
    re.DOTALL,
)


def parse_function_call(raw: str) -> dict[str, Any]:
    m = _CALL_RE.search(raw)
    if not m:
        raise ValueError("no <start_function_call>…<end_function_call> in model output")
    name = m.group("name")
    body = m.group("body").strip()
    arguments = _parse_call_body(body) if body else {}
    if not isinstance(arguments, dict):
        raise ValueError("parsed arguments are not an object")
    return {"name": name, "arguments": arguments}


def _parse_call_body(body: str) -> dict[str, Any]:
    """Parse `k:v,k2:<escape>str<escape>,...` into a dict."""
    out: dict[str, Any] = {}
    for key, raw_val in _split_top_level_pairs(body):
        out[key] = _coerce_value(raw_val)
    return out


def _split_top_level_pairs(body: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    i, n = 0, len(body)
    while i < n:
        # Read key up to ':'
        j = body.find(":", i)
        if j == -1:
            raise ValueError(f"expected ':' in argument body near offset {i}")
        key = body[i:j].strip()

        # Read value: either a <escape>…<escape> run or up to the next top-level ','
        k = j + 1
        if body.startswith("<escape>", k):
            end = body.find("<escape>", k + len("<escape>"))
            if end == -1:
                raise ValueError("unterminated <escape> in argument body")
            raw_val = body[k:end + len("<escape>")]
            i = end + len("<escape>")
        else:
            comma = body.find(",", k)
            if comma == -1:
                raw_val = body[k:].strip()
                i = n
            else:
                raw_val = body[k:comma].strip()
                i = comma
        pairs.append((key, raw_val))
        if i < n and body[i] == ",":
            i += 1
    return pairs


_ESCAPED = re.compile(r"^<escape>(.*)<escape>$", re.DOTALL)


def _coerce_value(raw: str) -> Any:
    raw = raw.strip()
    m = _ESCAPED.match(raw)
    if m:
        return m.group(1)
    # Try JSON-like literal coercion for ints / bools.
    if raw in ("true", "false"):
        return raw == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw  # fall back to raw string; downstream dispatch will validate
```

Deterministic decoding (`do_sample=False`) is a deliberate choice: function
calls should be reproducible for a given input, and greedy decoding is fine
for a heavily-fine-tuned narrow task.

The parser is deliberately conservative — it only extracts a single
`<start_function_call>…<end_function_call>` block. If the fine-tune ever
emits parallel calls (which v1 explicitly doesn't train for), we'll extend
this module rather than change the server contract.

### How `tools` flows into the wrapper

`TransformersModel` and `load_model` take a `tools` list. Build it once at
startup using the same `build_tools()` function that the training pipeline
uses (see docs/03). In `server.py`'s `lifespan`:

```python
from .tools import build_tools  # same function used by training/

...
tools = build_tools()
app.state.model = (
    StubModel() if config.USE_STUB_MODEL else load_model(config.MODEL_PATH, tools)
)
```

This keeps the tool surface defined in exactly one place — the
`ForecastClient` method signatures — which the training data and the
inference-time chat template both derive from.

## Dispatch layer

```python
# src/gemma_weather/dispatch.py
from __future__ import annotations
import inspect
from typing import Any

from .forecast_client import ForecastClient, TOOL_METHOD_NAMES

# Derive the allowlist from the canonical name tuple so dispatch,
# tool-schema generation, and the training data can never diverge. A
# hallucinated function name still can't call an unintended method.
_ALLOWED: frozenset[str] = frozenset(TOOL_METHOD_NAMES)


def dispatch(client: ForecastClient, name: str, arguments: dict[str, Any]) -> Any:
    if name not in _ALLOWED:
        raise KeyError(name)
    fn = getattr(client, name)
    sig = inspect.signature(fn)
    try:
        bound = sig.bind(**arguments)
    except TypeError as e:
        raise TypeError(str(e)) from e
    bound.apply_defaults()
    return fn(*bound.args, **bound.kwargs)
```

The allowlist is the belt-and-suspenders companion to the training signal —
even if the model emits a bogus name, the server can't be tricked into calling
something arbitrary on the client.

## Running locally

```bash
# dev, with stub model — no GPU required
USE_STUB_MODEL=true uvicorn gemma_weather.server:app --reload

# real model
MODEL_PATH=training/adapters/v1 uvicorn gemma_weather.server:app
```

Smoke test:

```bash
curl -s localhost:8000/infer \
  -H 'content-type: application/json' \
  -d '{"forecast_text":"what is the high tomorrow?"}' | jq
```

## Tests

- `test_server.py` with `fastapi.testclient.TestClient`:
  - Happy path with `StubModel` — response shape matches the contract.
  - Malformed JSON body → 422 (FastAPI).
  - `forecast_text` too short / too long → 422 (Pydantic).
  - Model returns no `<start_function_call>` block (bad stub) → 422 with
    `model_raw`.
  - Model returns unknown function name (stub emits
    `<start_function_call>call:unsupported{}<end_function_call>`) → 422.
  - Model returns wrong argument names (stub emits a call with an unknown
    kwarg) → 422.
  - Empty cache → 503.
- `test_model.py`:
  - `parse_function_call` round-trips for each getter's expected output,
    including escaped-string arguments and empty arg blocks.
  - Malformed outputs (missing end tag, unterminated `<escape>`,
    non-integer where int is expected) raise `ValueError`.
- `test_dispatch.py`:
  - Every allowlisted name dispatches to the matching method.
  - Non-allowlisted name (including `unsupported`) raises `KeyError`.
  - Missing / extra / wrong-type args raise `TypeError`.

## Acceptance criteria

- `POST /infer` round-trips a natural-language query → cached function result
  using the stub model, before the real model exists.
- Swapping `USE_STUB_MODEL=false` with a v1 adapter path produces correct
  results for the smoke set in doc 03.
- All error categories above produce clean, typed responses — no 500s on
  malformed model output.
- Server starts within ~5s on the stub path and within ~30s on the real
  model path (dominated by weight loading).
