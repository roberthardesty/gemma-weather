"""FunctionGemma inference wrapper, stub, and on-wire parser.

The parser understands FunctionGemma's function-call format (see
``docs/00-functiongemma-reference.md`` sections 8 and 11). The
:class:`TransformersModel` wrapper is the real-model path and lazy-imports
``transformers`` / ``torch`` so the stub path (used in tests and local dev)
has no heavy dependencies.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Protocol

# Required first sentence of the developer turn — see reference §7. Losing
# this phrase disables function-calling behavior on FunctionGemma.
TRIGGER_PHRASE = (
    "You are a model that can do function calling with the following functions"
)


class Model(Protocol):
    def generate(self, user_text: str) -> str: ...


# ── Real-model path ──────────────────────────────────────────────────────


class TransformersModel:
    """Real FunctionGemma inference via Hugging Face transformers.

    ``transformers`` is imported inside ``__init__`` so simply importing this
    module doesn't pull in torch. Construct one instance per process at
    startup; generation is thread-safe only in the sense that we serialize
    calls via ``anyio.to_thread.run_sync`` in the server.
    """

    def __init__(self, model_path: str, tools: list[dict[str, Any]]):
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoProcessor,
        )

        self.processor = AutoProcessor.from_pretrained(model_path, device_map="auto")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype="auto", device_map="auto"
        )
        self.tools = tools

    def generate(self, user_text: str) -> str:
        # Prepend today's date; matches the training prefix convention so
        # "Friday" / "this weekend" can be resolved to the correct offset.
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

        # skip_special_tokens=True strips turn / BOS tokens but leaves the
        # function-call tokens in place — that's the string we want to parse.
        return self.processor.decode(
            out[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()


# ── Stub for dev and tests ───────────────────────────────────────────────


class StubModel:
    """Returns a fixed FunctionGemma-formatted tool call.

    Used for local dev and integration tests so the whole request path can be
    exercised without the real model weights. The default reply targets
    ``get_current_conditions`` with no arguments; tests override ``reply``
    to inject malformed outputs or other function calls.
    """

    def __init__(
        self,
        reply: str = "<start_function_call>call:get_current_conditions{}<end_function_call>",
    ) -> None:
        self.reply = reply
        self.last_prompt: str | None = None

    def generate(self, user_text: str) -> str:
        self.last_prompt = user_text
        return self.reply


# ── Module-level glue ────────────────────────────────────────────────────


def load_model(path: str, tools: list[dict[str, Any]]) -> Model:
    """Load a real FunctionGemma model from a local directory."""
    return TransformersModel(path, tools)


def generate_function_call(model: Model, user_text: str) -> str:
    return model.generate(user_text)


# ── On-wire parser for FunctionGemma tool calls ──────────────────────────
#
# Format (reference §11):
#   <start_function_call>call:NAME{k:v,k2:<escape>string<escape>,...}<end_function_call>
# Values are either bare literals (ints, floats, bools) or strings wrapped
# in <escape>…<escape>. The v1 server only keeps the first call; parallel
# calls are out of scope for the v1 training surface.


_CALL_RE = re.compile(
    r"<start_function_call>call:(?P<name>[a-zA-Z_][a-zA-Z0-9_]*)"
    r"\{(?P<body>.*?)\}<end_function_call>",
    re.DOTALL,
)

_ESCAPED = re.compile(r"^<escape>(.*)<escape>$", re.DOTALL)


def parse_function_call(raw: str) -> dict[str, Any]:
    """Parse a FunctionGemma tool call into ``{name, arguments}``.

    Raises :class:`ValueError` for any output that can't be read as a well
    formed call. The caller is responsible for validating the argument
    shape against the target method's signature.
    """
    if not isinstance(raw, str):
        raise ValueError("model output must be a string")
    m = _CALL_RE.search(raw)
    if m is None:
        raise ValueError(
            "no <start_function_call>...<end_function_call> in model output"
        )
    name = m.group("name")
    body = m.group("body").strip()
    arguments = _parse_call_body(body) if body else {}
    return {"name": name, "arguments": arguments}


def _parse_call_body(body: str) -> dict[str, Any]:
    """Parse ``k:v,k2:<escape>str<escape>,...`` into a dict."""
    out: dict[str, Any] = {}
    for key, raw_val in _split_top_level_pairs(body):
        if not key:
            raise ValueError("empty argument key in call body")
        out[key] = _coerce_value(raw_val)
    return out


def _split_top_level_pairs(body: str) -> list[tuple[str, str]]:
    """Split a call body into ``(key, raw_value)`` pairs.

    The top-level separator is ``,`` but commas inside ``<escape>...<escape>``
    belong to the string value, not the separator. We walk the string by
    hand so we don't need a real grammar.
    """
    pairs: list[tuple[str, str]] = []
    i, n = 0, len(body)
    while i < n:
        # Read key up to the first top-level ':'.
        j = body.find(":", i)
        if j == -1:
            raise ValueError(
                f"expected ':' in argument body near offset {i}: {body!r}"
            )
        key = body[i:j].strip()

        # Read value: either a <escape>STRING<escape> run (which may contain
        # commas and braces) or a bare literal up to the next top-level ','.
        k = j + 1
        if body.startswith("<escape>", k):
            end = body.find("<escape>", k + len("<escape>"))
            if end == -1:
                raise ValueError("unterminated <escape> in argument body")
            raw_val = body[k : end + len("<escape>")]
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
        # Skip the separator before the next key.
        if i < n and body[i] == ",":
            i += 1
        elif i < n:
            raise ValueError(
                f"expected ',' or end of body near offset {i}: {body!r}"
            )
    return pairs


def _coerce_value(raw: str) -> Any:
    raw = raw.strip()
    m = _ESCAPED.match(raw)
    if m is not None:
        return m.group(1)
    if raw == "true":
        return True
    if raw == "false":
        return False
    if raw == "null":
        return None
    # Integer before float so we don't quietly widen 1 -> 1.0.
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    # Unknown literal — leave it as-is; dispatch will validate.
    return raw
