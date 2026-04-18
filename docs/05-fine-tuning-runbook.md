# Fine-tuning runbook

Step-by-step commands to go from a fresh checkout to a fine-tuned
FunctionGemma adapter plugged into the inference server. Run these on a
machine with an L4 / A100 GPU (Colab Pro L4 is the intended target; an A100
shortens training to roughly half the wall-clock).

If anything in this guide disagrees with the underlying docs, treat the
component docs (`docs/02`–`docs/04`) and the reference
(`docs/00-functiongemma-reference.md`) as authoritative — this file is a
procedural wrapper, not a design document.

## 0. Prerequisites

- GPU host with CUDA, bf16 support, and ≥ 24 GB VRAM (L4 or better).
- Python 3.10+.
- A HuggingFace account that has accepted the Gemma license on
  <https://huggingface.co/google/functiongemma-270m-it>.
- An HF token with **read** access (write access only if you plan to
  `push_to_hub` later). Create one at <https://huggingface.co/settings/tokens>.

## 1. Environment setup

```bash
# Fresh venv, outside the repo so the git tree stays clean.
python -m venv ~/venvs/gwtrain
source ~/venvs/gwtrain/bin/activate

# Editable install with the training extras.
cd /path/to/gemma-weather
pip install -U pip
pip install -e ".[train,dev]"

# Optional — flash-attn is a speedup on L4/A100. Skip on T4 or CPU.
pip install flash-attn --no-build-isolation   # safe to skip

# Log in to HuggingFace so the base model can be downloaded.
huggingface-cli login   # paste the token
# or, non-interactive:
# export HF_TOKEN=hf_xxx
```

Sanity check the install:

```bash
python -c "import torch, transformers, trl, datasets; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect `True` and the GPU name.

## 2. Run the unit tests (still CPU-only)

```bash
pytest -q
```

Expect 52 passing. If anything fails here, fix it before training — the
dataset generator and tool schemas are covered by these tests.

## 3. Generate the training dataset

```bash
# Full run: 2,000 train + 300 eval rows. Deterministic given --seed.
python -m training.generate_dataset --out training/dataset --seed 0
```

Expect: `wrote 2000 train + 300 eval rows to training/dataset`.

Spot-check a few rows:

```bash
python -c "
import json, random
rows = [json.loads(l) for l in open('training/dataset/train.jsonl')]
for r in random.sample(rows, 5):
    u = r['messages'][1]['content']
    fn = r['messages'][2]['tool_calls'][0]['function']
    print(u)
    print('  ->', fn['name'], fn['arguments'])
"
```

Scope distribution should land near `25% current / 40% daily / 25% hourly /
10% unsupported`. If a slice is drastically under-represented, rerun with a
different `--seed` — the distribution is probabilistic.

For a quick pipeline smoke before a real run:

```bash
python -m training.generate_dataset --out training/dataset --dry-run   # 30 + 10 rows
```

## 4. Launch fine-tuning

Default hyperparameters match Google's recipe (docs/03 §"Training
strategy"): full SFT, 8 epochs, lr 5e-5, batch 4, constant LR, bf16,
`packing=False`, `max_length=512`.

```bash
python -m training.train \
    --dataset-dir training/dataset \
    --output-dir training/adapters/v1
```

Expect 30–60 min on L4, faster on A100. TRL logs per-step loss; watch for
`eval_loss` dropping epoch-over-epoch. Early red flags:

- `eval_loss` flat or rising after epoch 2 → lr or data diversity issue.
- Loss NaN → bf16 overflow; try `--max-length 384` or drop to fp32.

Override defaults if VRAM is tight:

```bash
python -m training.train \
    --dataset-dir training/dataset \
    --output-dir training/adapters/v1 \
    --batch-size 2 \
    --max-length 384
```

The run writes:

- `training/adapters/v1/` — self-contained model (model.safetensors, config,
  tokenizer) you can load with `AutoProcessor` + `AutoModelForCausalLM`.
- `training/adapters/v1/runs/` — TensorBoard logs.

Peek at training curves while it runs:

```bash
tensorboard --logdir training/adapters/v1/runs --port 6006
```

## 5. Evaluate the checkpoint

Strict tool-call comparison: parses the model's output, compares `name` and
`arguments` against the gold call for each eval row.

```bash
python -m training.eval \
    --model-dir training/adapters/v1 \
    --eval-file training/dataset/eval.jsonl \
    --report-file training/adapters/v1/eval_report.json
```

Output is JSON with the three docs/03 metrics plus a per-function
breakdown. Targets:

| Metric | Target |
|--------|--------|
| `valid_format_rate` | ≥ 0.99 |
| `name_accuracy`     | ≥ 0.95 |
| `exact_match`       | ≥ 0.85 |

Per-function `exact_match` below 0.75 on any single getter is a signal that
that scope is under-trained — regenerate with a bigger `--n-train` or
expand the relevant template pool in `training/generate_dataset.py`.

## 6. Smoke-test the fine-tuned model end-to-end

Point the inference server at the new adapter:

```bash
export MODEL_PATH=training/adapters/v1
export USE_STUB_MODEL=false
export LATITUDE=37.7749
export LONGITUDE=-122.4194

uvicorn gemma_weather.server:app --host 127.0.0.1 --port 8000
```

In another shell:

```bash
curl -s http://127.0.0.1:8000/healthz | jq
curl -s -X POST http://127.0.0.1:8000/infer \
    -H 'content-type: application/json' \
    -d '{"text":"How hot will it be tomorrow?"}' | jq
```

Expect a JSON response whose `result` is a voice-ready sentence like
`"The forecast for tomorrow is rain showers with a high of 64 ..."`.

Run the same for representative queries covering all three scopes:

```bash
for q in \
  "What's the weather like right now?" \
  "Is it going to rain tomorrow?" \
  "Temperature in 3 hours?" \
  "Weather this weekend?" \
  "Who won the basketball game last night?"
do
  echo ">> $q"
  curl -s -X POST http://127.0.0.1:8000/infer -H 'content-type: application/json' \
       -d "{\"text\":\"$q\"}" | jq -c .
  echo
done
```

The off-topic query should return a 422 (unsupported sentinel); the others
should return 200 with valid sentences.

## 7. Iterate

If metrics are short of target:

- **Low `name_accuracy`** → the model confuses scopes. Add more
  templates that are unambiguous in scope (e.g. stronger "right now"
  markers on current, explicit "in N hours" on hourly).
- **Low `exact_match` on `get_detailed_summary`** → day-phrase resolution
  is fragile. Add more paraphrases per phrase in `_day_phrases_for` and
  regenerate.
- **Low `valid_format_rate`** → the model isn't emitting the special
  tokens cleanly. Usually means training too short — add epochs before
  touching the data.

Versioning: never overwrite `training/adapters/v1`. Bump to `v2` for the
next run so you can roll back.

## 8. (Optional) Push to HuggingFace Hub

Not enabled by default — docs/03 keeps v1 local. When ready:

```python
# one-liner in a Python shell
from transformers import AutoModelForCausalLM, AutoProcessor
m = AutoModelForCausalLM.from_pretrained("training/adapters/v1")
p = AutoProcessor.from_pretrained("training/adapters/v1")
m.push_to_hub("your-org/gemma-weather-v1", private=True)
p.push_to_hub("your-org/gemma-weather-v1", private=True)
```

Requires a write-scoped HF token.

## Troubleshooting quick reference

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `OSError: google/functiongemma-270m-it ... 401` | HF token missing or license not accepted | `huggingface-cli login`; accept terms on model page |
| `ValueError: bf16 is not supported` | GPU is not Ampere or newer | fall back to fp16: edit `train.py`'s `SFTConfig` or use a T4 with LoRA (see docs/03) |
| Training hangs at "Loading checkpoint shards" | Slow HF download | set `HF_HUB_ENABLE_HF_TRANSFER=1` and `pip install hf_transfer` |
| `valid_format_rate < 0.5` in eval | Wrong chat template — tokenizer vs. processor mismatch | eval uses `AutoProcessor` (docs/00 §10). Re-save with `trainer.save_model` + `tokenizer.save_pretrained` so both are present. |
| `Operation not permitted` deleting files in the repo | Working in a Cowork sandbox mount | delete from the host shell, not the sandbox |
