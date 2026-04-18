"""Evaluator for a fine-tuned FunctionGemma checkpoint.

Reads ``training/dataset/eval.jsonl``, generates one tool call per row using
the model at ``--model-dir``, parses it with
:func:`gemma_weather.model.parse_function_call`, and compares the decoded
``{name, arguments}`` to the gold tool call in the row.

Reports the three metrics from docs/03:

* ``valid_format_rate`` — output parses without error.
* ``name_accuracy`` — predicted ``name`` matches gold.
* ``exact_match`` — name AND all argument keys/values match.

Plus a per-function breakdown so weak spots show up early.

Usage::

    python -m training.eval \
        --model-dir training/adapters/v1 \
        --eval-file training/dataset/eval.jsonl \
        --report-file training/adapters/v1/eval_report.json

Status: **scaffold**. Runnable once a checkpoint exists and
``transformers`` is installed; otherwise imports are lazy.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from gemma_weather.model import parse_function_call


def _load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _gold_call(row: dict) -> tuple[str, dict]:
    call = row["messages"][-1]["tool_calls"][0]["function"]
    return call["name"], dict(call.get("arguments", {}))


def _run_model(
    model_dir: Path, rows: list[dict], max_new_tokens: int = 128
) -> list[str]:
    """Generate raw output strings for each eval row.

    Imports ``transformers`` and ``torch`` lazily.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype="auto",
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()

    outputs: list[str] = []
    for row in rows:
        messages = row["messages"][:2]  # developer + user
        inputs = processor.apply_chat_template(
            messages,
            tools=row["tools"],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)

        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
            )

        new_tokens = out_ids[0, inputs["input_ids"].shape[1]:]
        decoded = processor.tokenizer.decode(
            new_tokens, skip_special_tokens=True
        )
        outputs.append(decoded)
    return outputs


def score(
    rows: list[dict], model_outputs: list[str]
) -> dict[str, Any]:
    assert len(rows) == len(model_outputs)

    n = len(rows)
    parsed_ok = 0
    name_ok = 0
    exact_ok = 0
    per_fn_total: Counter[str] = Counter()
    per_fn_exact: Counter[str] = Counter()
    failures: list[dict] = []

    for row, raw in zip(rows, model_outputs):
        gold_name, gold_args = _gold_call(row)
        per_fn_total[gold_name] += 1

        try:
            parsed = parse_function_call(raw)
        except ValueError as e:
            failures.append(
                {
                    "kind": "parse_error",
                    "gold_name": gold_name,
                    "raw": raw,
                    "error": str(e),
                }
            )
            continue
        parsed_ok += 1

        if parsed["name"] == gold_name:
            name_ok += 1
            if parsed["arguments"] == gold_args:
                exact_ok += 1
                per_fn_exact[gold_name] += 1
            else:
                failures.append(
                    {
                        "kind": "arg_mismatch",
                        "gold_name": gold_name,
                        "gold_args": gold_args,
                        "pred_args": parsed["arguments"],
                        "raw": raw,
                    }
                )
        else:
            failures.append(
                {
                    "kind": "name_mismatch",
                    "gold_name": gold_name,
                    "pred_name": parsed["name"],
                    "raw": raw,
                }
            )

    per_fn_breakdown: dict[str, dict[str, float]] = {}
    for name, total in per_fn_total.items():
        exact = per_fn_exact[name]
        per_fn_breakdown[name] = {
            "count": total,
            "exact_match": exact / total if total else 0.0,
        }

    return {
        "n": n,
        "valid_format_rate": parsed_ok / n if n else 0.0,
        "name_accuracy": name_ok / n if n else 0.0,
        "exact_match": exact_ok / n if n else 0.0,
        "per_function": per_fn_breakdown,
        "failures_sample": failures[:20],
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument(
        "--eval-file", type=Path, default=Path("training/dataset/eval.jsonl")
    )
    p.add_argument("--report-file", type=Path, default=None)
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args(argv)

    rows = _load_jsonl(args.eval_file)
    outputs = _run_model(
        args.model_dir, rows, max_new_tokens=args.max_new_tokens
    )
    report = score(rows, outputs)
    report_json = json.dumps(report, indent=2)
    print(report_json)
    if args.report_file:
        args.report_file.parent.mkdir(parents=True, exist_ok=True)
        args.report_file.write_text(report_json)


if __name__ == "__main__":  # pragma: no cover
    main()
