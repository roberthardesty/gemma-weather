# Component 2 — Fine-tuning FunctionGemma

Fine-tune `google/functiongemma-270m-it` on the 3-function tool surface
defined in [docs/02](02-forecast-client.md) so it reliably emits correct
function calls for natural-language questions about the cached forecast.

This doc focuses on project-specific decisions. Model facts, tokens, chat
format, and Google's official training recipe live in
[docs/00-functiongemma-reference.md](00-functiongemma-reference.md); that
file is the source of truth for anything format-related and must be read
before implementing this component.

## Base model

- **`google/functiongemma-270m-it`** — Gemma 3 270M, fine-tuned by Google for
  function calling. 32K context. English only.
- Access is license-gated on HuggingFace; each contributor must accept the
  Gemma terms and provision an HF token (read for inference, write for
  `push_to_hub`).

## Training strategy

### Full SFT via TRL `SFTTrainer` (default)

At 270M params, full supervised fine-tuning fits on one L4 (24GB) at batch 4,
`max_length=512`, bf16. We follow Google's official recipe:

- Full SFT, not LoRA. The model is small enough that LoRA's memory savings
  aren't needed, and tracking exactly one set of weights is simpler.
- 8 epochs, lr 5e-5, constant LR schedule, `adamw_torch_fused`, `packing=False`.
- See section 12 of the reference doc for the full `SFTConfig` and training
  script. This project uses those values as-is for v1.

LoRA / QLoRA remain reasonable fallbacks if training hardware becomes
constrained (e.g. Colab free T4 only). Do not switch to LoRA by default —
only if a hardware limit forces it.

### Single call per response (v1 decision)

FunctionGemma supports parallel tool calls, but the v1 dataset teaches the
model to emit **exactly one** call per response. Rationale:

- Our cached-getter surface is small; multi-part queries ("high AND low
  tomorrow?") are uncommon and can be re-asked.
- Single-call training simplifies eval (one call per gold label) and
  dispatch (one result per response).

Parallel calls are a v2 option, not a v1 requirement.

### Date handling (v1 decision)

The getters in docs/02 take relative day offsets (0 = today, 1 = tomorrow, …).
Phrases like "Friday" or "this weekend" need to be resolved relative to the
current date at inference. Rather than teaching the model date arithmetic, we
**prepend the current date to the user turn** in both training and inference:

```
{"role": "user", "content": "Today is 2026-04-17. Is it going to rain this weekend?"}
```

The dataset generator writes the `Today is YYYY-MM-DD.` prefix into every
training example, with the date randomized per-example so the model doesn't
overfit to one specific day-of-week/offset alignment. The inference server
prepends the real current date at request time.

### Unsupported-query handling

Off-topic queries ("who won the game last night?") must still produce a
parseable response — otherwise the server has no way to fail cleanly. The
dataset includes a small `unsupported` sentinel: the model is trained to emit
`{"name": "unsupported", "arguments": {}}` (in FunctionGemma's on-wire format)
for anything outside the weather domain. Dispatch treats `unsupported` as a
422. See dispatch in docs/04.

## Tool surface

The 3 getters from docs/02 become the `TOOLS` list. Build it by
introspecting `ForecastClient` — the docstrings in docs/02 are already in
Google-style `Args:` format, which is what `get_json_schema` needs. The
canonical name list lives in `forecast_client.TOOL_METHOD_NAMES`; both the
inference server and `training/tools.py` pull from it so the schemas never
drift from the method signatures:

```python
# src/gemma_weather/tools.py (re-exported by training/tools.py)
from transformers.utils import get_json_schema

from .forecast_client import ForecastClient, TOOL_METHOD_NAMES  # names = (
    # "get_current_conditions",
    # "get_detailed_summary",
    # "get_hourly_forecast",
# )


def build_tools() -> list[dict]:
    # Dummy coords — we only need bound methods for signature introspection.
    c = ForecastClient(0.0, 0.0)
    return [get_json_schema(getattr(c, name)) for name in TOOL_METHOD_NAMES]
```

Making `TOOLS` a function (not a static JSON file) keeps it in lock-step with
the real method signatures — if docs/02 drifts, regenerating the dataset
picks up the drift automatically.

## Dataset

### Row schema

Each row is HF chat format with a top-level `tools` list. Mirrors Google's
`create_conversation` pattern from the reference doc.

```json
{
  "messages": [
    {"role": "developer",
     "content": "You are a model that can do function calling with the following functions"},
    {"role": "user",
     "content": "Today is 2026-04-17. How hot is it going to get tomorrow?"},
    {"role": "assistant",
     "tool_calls": [{
       "type": "function",
       "function": {
         "name": "get_detailed_summary",
         "arguments": {"day_offset": 1}
       }
     }]}
  ],
  "tools": [/* output of build_tools() */]
}
```

Rules:

- Developer turn content is **exactly** the trigger phrase. No weather-domain
  text there; FunctionGemma treats that turn as the tool declaration site and
  adds tool schemas via the chat template's `tools=` argument.
- User turn **must start** with `Today is YYYY-MM-DD. ` (with the space).
- Assistant turn contains exactly one `tool_calls` entry. No `content` string.
- Arguments object contains JSON primitives only (integers for offsets).

### Coverage

Aim for broad paraphrase coverage across each getter. Scope-selection is
simpler than in earlier drafts — there's one current getter, one daily
getter, and one hourly getter, so the model mostly has to detect "right
now" vs. "a specific day" vs. "a specific hour":

- **Phrasing variety** — "the high tomorrow", "how hot will it get tomorrow",
  "tomorrow's max temp", "is tomorrow going to be hot", "give me the full
  outlook for Saturday".
- **All valid arg values** — `day_offset` 0..6 for `get_detailed_summary`,
  `hour_offset` 0..167 for `get_hourly_forecast`.
- **Day expressions** — "today", "tonight", "tomorrow", "day after tomorrow",
  weekday names Mon–Sun, "in N days" (N = 1..6), "this weekend" → Saturday,
  "next Monday" → next-week offset computed from the example's date.
- **Randomized dates** — each row's `Today is YYYY-MM-DD.` prefix is sampled
  from a year-wide range so weekday↔offset mappings don't collapse onto a
  single calendar alignment.
- **Scope cues** — "right now" / "currently" / "outside" → `get_current_conditions`;
  any day-scoped question → `get_detailed_summary` with the appropriate
  `day_offset`; explicit hour offsets ("in N hours", "at Xpm") →
  `get_hourly_forecast`.

### Negative / off-topic

- ~10% of the dataset (~200 rows) is off-topic text with the `unsupported`
  sentinel as the label. Variety of domains — sports, finance, recipes — so
  the model learns "not weather" as a class, not "not these words."

### Sizes (POC targets)

| Slice          | Count             |
|----------------|-------------------|
| Training       | ~2,000            |
| Held-out eval  | ~300              |
| Smoke / regression | ~50 hand-written |

Small enough to regenerate in minutes when the tool surface changes; large
enough to move accuracy meaningfully above the 0-shot BFCL baseline.

### Generation pipeline

`training/generate_dataset.py`, roughly:

1. Call `build_tools()` to get the TOOLS list.
2. For each `(function_name, arg_combination)` sample a target `day_offset`
   or `hour_offset` and a random date.
3. Prompt a capable LLM (Claude or GPT) with few-shot examples to produce
   ~5–10 paraphrases per sample, varying phrasing style.
4. Compute the *expected* `arguments` from the day phrase + sampled date.
5. Validate: arg values in range, no stray PII, paraphrase plausibly matches
   the function's purpose.
6. Emit rows in the schema above. Include `unsupported` rows as their own
   pass.
7. Shuffle; 85/15 split; write `training/dataset/{train,eval}.jsonl`.

Determinism: `--seed` flag. Fast iteration: `--dry-run` generates 5
paraphrases per function.

## Training script

```python
# training/train.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

BASE_MODEL = "google/functiongemma-270m-it"
OUTPUT_DIR = "training/adapters/v1"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype="auto",
    device_map="auto",
    attn_implementation="eager",
)

train_ds = load_dataset("json", data_files="training/dataset/train.jsonl")["train"]
eval_ds  = load_dataset("json", data_files="training/dataset/eval.jsonl")["train"]

args = SFTConfig(
    output_dir=OUTPUT_DIR,
    max_length=512,
    packing=False,
    num_train_epochs=8,
    per_device_train_batch_size=4,
    gradient_checkpointing=False,
    optim="adamw_torch_fused",
    logging_steps=1,
    eval_strategy="epoch",
    learning_rate=5e-5,
    fp16=(model.dtype == torch.float16),
    bf16=(model.dtype == torch.bfloat16),
    lr_scheduler_type="constant",
    report_to="tensorboard",
    push_to_hub=False,  # local v1; flip later if we want Hub-hosted checkpoints
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
```

Notes:

- Pass `processing_class=tokenizer` — TRL uses it to apply the chat template,
  which wires up the FunctionGemma-specific tokens from the top-level `tools`
  field on each row.
- `packing=False` matches Google's example. Packing concatenates examples to
  fill `max_length`; for a narrow, single-turn task it tends to hurt more
  than it helps.
- Keep `gradient_checkpointing=False` — Google's config notes this is
  incompatible with the caching path used here.

## Hardware

- **Target:** one NVIDIA L4 (24GB) or A100 (40GB). Colab Pro with L4 runtime
  is the default execution environment for the POC.
- **Flash attention:** optional; `%pip install flash-attn` on supported GPUs
  (L4, A100). Google quotes up to 3× speedup.
- **Rough budget:** ~2,000 examples × 8 epochs at bsz 4, `max_length=512` —
  expect 30–60 min on an L4, faster on A100.

## Evaluation

`training/eval.py` — strict tool-call comparison, not substring matching.

For each eval row:

1. Build a prompt from `messages[:2]` (developer + user) and the row's
   `tools` list using `tokenizer.apply_chat_template(..., tools=TOOLS,
   add_generation_prompt=True)`.
2. Generate with `pad_token_id=tokenizer.eos_token_id, max_new_tokens=128`,
   greedy (`do_sample=False`).
3. Decode with `skip_special_tokens=True` (FunctionGemma's function-call
   tokens survive this flag; see the reference doc).
4. Parse the generated string using the tool-call parser defined in docs/04
   (`_parse_function_call`).
5. Compare parsed `{name, arguments}` against the gold
   `messages[2].tool_calls[0].function`.

### Metrics

- **`valid_format_rate`** — model output parses without error. Target ≥ 0.99.
- **`name_accuracy`** — predicted `name` matches gold. Target ≥ 0.95.
- **`exact_match`** — `name` AND all argument keys/values match. Target ≥ 0.85.

Report a per-function breakdown so under-performing getters show up early
(`get_hourly_forecast` is the most likely weak spot because of its wide
arg range; `get_detailed_summary` day_offset accuracy across "Friday" /
"next Monday" / "in 4 days" phrasings is the next most likely failure
mode).

### Regression set

A ~50-row hand-written smoke file (`training/dataset/smoke.jsonl`) runs in CI
against the current `v1` model. Any drop is a blocker on touching the dataset
or training code.

## Export and versioning

- Full SFT → `trainer.save_model(OUTPUT_DIR)` writes a self-contained model
  directory. No LoRA merging step required.
- Versioned directories: `training/adapters/v1`, `v2`, … — never overwrite.
  Each version contains:
  - the model files (`model.safetensors` etc.)
  - a snapshot of `train.py` used
  - the hash of the training dataset
  - the `eval.py` report (JSON)
- `MODEL_PATH` in the server config (docs/04) points at a specific version
  directory.
- Pushing to HuggingFace Hub is off for v1. If we enable it later, set
  `push_to_hub=True` + an org repo under our HF account.
- LiteRT / GGUF export for on-device deployment is out of scope for v1.

## Acceptance criteria

- `training/generate_dataset.py` produces `train.jsonl` + `eval.jsonl` from
  the live `build_tools()` definition. Rerun is reproducible given a seed.
- `training/train.py` runs end-to-end on Colab L4 and produces
  `training/adapters/v1/`.
- `training/eval.py` loads that directory and reports
  `valid_format_rate`, `name_accuracy`, `exact_match`, plus a per-function
  table.
- v1 hits the accuracy targets above on the held-out eval set.
- The saved model directory loads in the inference server (docs/04) via
  `AutoProcessor` + `AutoModelForCausalLM` and passes the smoke set.
