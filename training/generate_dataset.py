"""Dataset generator for FunctionGemma fine-tuning.

Produces ``training/dataset/train.jsonl`` and ``training/dataset/eval.jsonl``
in the HF chat + top-level ``tools`` format consumed by TRL ``SFTTrainer``.

Generation strategy (no external LLM required)
==============================================

The generator combines three ingredients:

1. **Templates with slots** — hand-written question patterns per scope
   (``get_current_conditions``, ``get_detailed_summary``, ``get_hourly_forecast``).
   Daily and hourly templates have a ``{when}`` / ``{n}`` slot that gets
   filled with a *day phrase* or *hour phrase*.
2. **Day-phrase resolution** — phrases like "Friday", "next Monday", or
   "this weekend" are resolved to an integer ``day_offset`` against the
   *sampled date* on the user turn, so the model sees many different
   weekday↔offset alignments.
3. **Per-example ``Today is YYYY-MM-DD.`` prefix** — every user turn starts
   with a randomly sampled date, matching the inference-time convention
   (see docs/03 §"Date handling").

For v1 this produces ~2,000 training rows × ~300 eval rows with variety
across phrasings, day phrases, and hour offsets — enough to fine-tune a
270M model without needing an LLM paraphraser. A richer paraphrase step
(Claude/GPT in the loop) is a v2 nice-to-have; the current output has
enough lexical diversity for the scope-picking task.

Usage::

    python -m training.generate_dataset --out training/dataset --seed 0
    python -m training.generate_dataset --out training/dataset --dry-run
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from training.tools import build_tools

# ---------------------------------------------------------------------------
# Templates. Each template is a Python format string. Daily and hourly
# templates include a ``{when}`` / ``{n}`` slot; current-conditions templates
# do not.
# ---------------------------------------------------------------------------


CURRENT_TEMPLATES: tuple[str, ...] = (
    "How's the weather right now?",
    "What's it like outside?",
    "What's the weather like?",
    "Current weather?",
    "Temperature right now?",
    "How hot is it right now?",
    "How cold is it outside?",
    "What's the temperature outside?",
    "Is it raining?",
    "Is it raining right now?",
    "How windy is it outside?",
    "Wind speed right now?",
    "How humid is it?",
    "What's the humidity right now?",
    "Weather outside?",
    "Current conditions?",
    "What are the current conditions?",
    "Tell me the current temperature.",
    "Is it sunny out?",
    "Is it cloudy right now?",
    "How muggy is it?",
    "Is it cold outside?",
    "Do I need a jacket right now?",
    "What's it feel like out there?",
    "How's it looking outside?",
    "Give me the current weather.",
)


DAILY_TEMPLATES: tuple[str, ...] = (
    "What's the weather {when}?",
    "What's the forecast {when}?",
    "How's the weather going to be {when}?",
    "Give me the full forecast {when}.",
    "What's the high {when}?",
    "How hot will it get {when}?",
    "What's the low {when}?",
    "How cold will it get {when}?",
    "Will it rain {when}?",
    "Is it going to rain {when}?",
    "How much rain {when}?",
    "What's the chance of rain {when}?",
    "Chance of precipitation {when}?",
    "How windy will it be {when}?",
    "Wind speed {when}?",
    "When does the sun rise {when}?",
    "Sunrise time {when}?",
    "What time is sunset {when}?",
    "When's sunset {when}?",
    "Weather outlook {when}?",
    "I'm planning a hike {when} — what's the forecast?",
    "Should I bring an umbrella {when}?",
    "What should I wear {when}?",
    "Is it going to be sunny {when}?",
    "Is it going to be cold {when}?",
    "Full forecast {when}.",
    "Give me the weather outlook {when}.",
    "Weather report {when}?",
    "What kind of weather are we getting {when}?",
    "Tell me about the weather {when}.",
)


HOURLY_TEMPLATES: tuple[str, ...] = (
    "What will the temperature be in {n} hours?",
    "Temperature {n} hours from now?",
    "How hot will it be in {n} hours?",
    "How cold will it be in {n} hours?",
    "Will it rain in {n} hours?",
    "Chance of rain in {n} hours?",
    "What's the wind going to do in {n} hours?",
    "Wind speed {n} hours from now?",
    "Forecast for {n} hours from now?",
    "In {n} hours, how hot will it be?",
    "What's the hourly forecast for {n} hours out?",
    "What's the weather like {n} hours from now?",
    "How's the weather going to be in {n} hours?",
    "What's it going to feel like in {n} hours?",
    "Give me the forecast for {n} hours out.",
)


UNSUPPORTED_PROMPTS: tuple[str, ...] = (
    "Who won the basketball game last night?",
    "What's the stock price of GOOG?",
    "Give me a recipe for banana bread.",
    "Translate 'good morning' to Japanese.",
    "What time does the pharmacy close?",
    "How many ounces are in a cup?",
    "What's the capital of France?",
    "Can you book me a flight to Seattle?",
    "Remind me to call my mom tomorrow.",
    "Set a timer for 10 minutes.",
    "Play some music.",
    "Turn off the lights.",
    "What's 15 percent of 80?",
    "Who wrote Hamlet?",
    "When is Mother's Day this year?",
    "What's on my calendar tomorrow?",
    "Send a text to Alex.",
    "What's the traffic like?",
    "How tall is Mount Everest?",
    "Recommend a good book.",
    "Tell me a joke.",
    "What's the news today?",
    "How do I say 'thank you' in Spanish?",
    "Convert 10 USD to EUR.",
    "What's a good restaurant near me?",
    "What's the score of the Lakers game?",
    "Order me a pizza.",
    "Schedule a meeting for Tuesday.",
    "How many calories in an apple?",
    "Who's the president of Brazil?",
)


# ---------------------------------------------------------------------------
# Day- and hour-phrase resolution.
# ---------------------------------------------------------------------------


_WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _next_weekday_offset(today: date, target_weekday: int) -> int:
    """Offset (1..7) to the next occurrence of ``target_weekday``.

    Never returns 0 — "Friday" spoken on a Friday means *next* Friday, not
    today.
    """
    delta = (target_weekday - today.weekday()) % 7
    return delta if delta != 0 else 7


def _day_phrases_for(today: date) -> list[tuple[str, int]]:
    """All ``(phrase, day_offset)`` pairs valid for this sampled date.

    Phrases whose resolved offset falls outside the getter's 0..6 window are
    dropped so we never generate a row the getter can't answer.
    """
    phrases: list[tuple[str, int]] = [
        ("today", 0),
        ("tonight", 0),
        ("tomorrow", 1),
        ("the day after tomorrow", 2),
    ]

    # Weekday phrasings — each weekday yields at most one offset in 1..6.
    for wd_idx, wd_name in enumerate(_WEEKDAY_NAMES):
        off = _next_weekday_offset(today, wd_idx)
        if 1 <= off <= 6:
            phrases.append((wd_name, off))
            phrases.append((f"on {wd_name}", off))
            phrases.append((f"next {wd_name}", off))
            phrases.append((f"this coming {wd_name}", off))

    # Relative-day phrases.
    for n in range(2, 7):
        phrases.append((f"in {n} days", n))
        phrases.append((f"{n} days from now", n))

    # "This weekend" → next Saturday, if Saturday is within the window.
    saturday_off = _next_weekday_offset(today, 5)
    if 1 <= saturday_off <= 6:
        phrases.append(("this weekend", saturday_off))

    return phrases


def _sample_hour_offset(rng: random.Random) -> int:
    """Bias sampling toward the near-term hours most users ask about."""
    # 80% of mass on 1..24; 20% on the longer tail 25..167.
    if rng.random() < 0.8:
        return rng.randint(1, 24)
    return rng.randint(25, 167)


# ---------------------------------------------------------------------------
# Row construction.
# ---------------------------------------------------------------------------


TRIGGER = "You are a model that can do function calling with the following functions"


@dataclass(frozen=True)
class Example:
    """One resolved ``(user_text, function_name, arguments)`` triple."""

    user: str
    name: str
    arguments: dict[str, Any]


def _sample_date(rng: random.Random) -> date:
    """Sample a date from a full year window so weekday alignments vary."""
    base = date(2026, 1, 1)
    return base + timedelta(days=rng.randint(0, 364))


def _draw_current(rng: random.Random) -> Example:
    template = rng.choice(CURRENT_TEMPLATES)
    return Example(template, "get_current_conditions", {})


def _draw_daily(rng: random.Random, today: date) -> Example:
    phrase, offset = rng.choice(_day_phrases_for(today))
    template = rng.choice(DAILY_TEMPLATES)
    return Example(
        template.format(when=phrase),
        "get_detailed_summary",
        {"day_offset": offset},
    )


def _draw_hourly(rng: random.Random) -> Example:
    n = _sample_hour_offset(rng)
    template = rng.choice(HOURLY_TEMPLATES)
    return Example(
        template.format(n=n),
        "get_hourly_forecast",
        {"hour_offset": n},
    )


def _draw_unsupported(rng: random.Random) -> Example:
    return Example(rng.choice(UNSUPPORTED_PROMPTS), "unsupported", {})


# Scope mix: 25% current, 40% daily, 25% hourly, 10% unsupported. Roughly
# tracks how we expect real voice traffic to be distributed.
_SCOPE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("current", 0.25),
    ("daily", 0.40),
    ("hourly", 0.25),
    ("unsupported", 0.10),
)


def _draw_example(rng: random.Random, today: date) -> Example:
    r = rng.random()
    cum = 0.0
    for scope, weight in _SCOPE_WEIGHTS:
        cum += weight
        if r < cum:
            if scope == "current":
                return _draw_current(rng)
            if scope == "daily":
                return _draw_daily(rng, today)
            if scope == "hourly":
                return _draw_hourly(rng)
            return _draw_unsupported(rng)
    # Unreachable — weights sum to 1.0.
    return _draw_current(rng)


def _make_row(ex: Example, today: date, tools: list[dict]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "developer", "content": TRIGGER},
            {
                "role": "user",
                "content": f"Today is {today.isoformat()}. {ex.user}",
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": ex.name,
                            "arguments": ex.arguments,
                        },
                    }
                ],
            },
        ],
        "tools": tools,
    }


# ---------------------------------------------------------------------------
# Top-level API.
# ---------------------------------------------------------------------------


def generate(
    *,
    n_train: int,
    n_eval: int,
    seed: int,
    dry_run: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Generate ``(train_rows, eval_rows)``.

    Deterministic given ``seed``. Sizes ``n_train`` / ``n_eval`` default to
    the docs/03 targets (2000 / 300). ``dry_run`` shrinks both to ~30 for a
    quick shape check.
    """
    if dry_run:
        n_train = 30
        n_eval = 10

    rng = random.Random(seed)
    tools = build_tools()

    def _roll(n: int) -> list[dict]:
        rows: list[dict] = []
        while len(rows) < n:
            today = _sample_date(rng)
            ex = _draw_example(rng, today)
            rows.append(_make_row(ex, today, tools))
        return rows

    return _roll(n_train), _roll(n_eval)


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="training/dataset", type=Path)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--n-train", default=2000, type=int)
    p.add_argument("--n-eval", default=300, type=int)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    train, eval_ = generate(
        n_train=args.n_train,
        n_eval=args.n_eval,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    _write_jsonl(args.out / "train.jsonl", train)
    _write_jsonl(args.out / "eval.jsonl", eval_)
    print(
        f"wrote {len(train)} train + {len(eval_)} eval rows to {args.out}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
