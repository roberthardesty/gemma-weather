# FunctionGemma — Reference

Ground-truth facts about FunctionGemma, pulled from the official Google docs at
<https://ai.google.dev/gemma/docs/functiongemma> and its sub-pages (model card,
formatting & best practices, function calling with HF, full function calling
sequence, fine-tuning). This file exists so component docs that touch the model
can cite a single source instead of re-describing it.

> **History.** An earlier draft of `docs/03-fine-tune-function-gemma.md`
> assumed FunctionGemma was a generic term for "a Gemma variant for function
> calling" and proposed LoRA-via-Unsloth with a JSON output format. It has
> since been revised against this reference (see section 14 for the diff).

## 1. What FunctionGemma is

- A **Gemma 3 270M** variant, specialized by Google for function calling.
- Same architecture as Gemma 3, but a **different chat format and tokenizer**
  with function-calling-specific special tokens.
- Explicitly positioned as a **base for fine-tuning**, not a drop-in
  zero-shot tool-caller:

  > *"FunctionGemma is not intended for use as a direct dialogue model. NOTE:
  > FunctionGemma is intended to be fine-tuned for your specific
  > function-calling task, including multi-turn use cases."*

- Target deployment is **local / on-device / edge** — fast, private, small.

## 2. Model identifiers and access

| Location        | Handle / URL |
|-----------------|--------------|
| HuggingFace     | `google/functiongemma-270m-it` — <https://huggingface.co/google/functiongemma-270m-it> |
| Kaggle          | `google/functiongemma` — <https://www.kaggle.com/models/google/functiongemma/> |
| Vertex AI Garden| <https://console.cloud.google.com/vertex-ai/publishers/google/model-garden/functiongemma> |
| License         | Gemma terms — <https://ai.google.dev/gemma/terms> |

Model access is license-gated. You must accept the Gemma terms on HuggingFace
and use an HF token with read (for inference) or write (for fine-tuning / push
to Hub) access.

## 3. Model card facts

- **Parameters:** ~270M.
- **Training tokens:** 6T.
- **Knowledge cutoff:** August 2024.
- **Context window:** 32K tokens input, up to 32K generated per request.
- **Modality:** text in / text out. English only in Google's testing.
- **Training data:** "Public Tool Definitions (common APIs from the web)" plus
  "Tool Use Interactions (mix of prompts, function calls, responses, and
  natural language summaries)." CSAM / sensitive / quality filtering applied.
- **On-device numbers (Samsung S25 Ultra, LiteRT XNNPACK, 4 threads,
  dynamic_int8, 1024 ctx):** prefill 1,718 tok/s, decode 125.9 tok/s,
  TTFT 0.3s, model size 288 MB, peak RSS 551 MB.

### 0-shot BFCL scores (pre-fine-tune)

| Benchmark                     | Score  |
|-------------------------------|--------|
| BFCL Simple                   | 61.6%  |
| BFCL Multiple                 | 63.5%  |
| BFCL Parallel                 | 39.0%  |
| BFCL Parallel Multiple        | 29.5%  |
| BFCL Live Simple              | 36.2%  |
| BFCL Live Multiple            | 25.7%  |
| BFCL Live Parallel            | 22.9%  |
| BFCL Live Parallel Multiple   | 20.8%  |
| BFCL Relevance                | 61.1%  |
| BFCL Irrelevance              | 73.7%  |

Google's own example shows a large fine-tune swing on their Mobile Actions
dataset: **58% → 85% accuracy**.

## 4. Scope of what the model was trained for

- **Single turn** — user query → one tool call. ✅ Trained.
- **Parallel** — one user query → multiple independent tool calls emitted in
  the same response. ✅ Trained.
- **Multi-step / chained** (output of Tool A feeds Tool B, e.g. "roll a d20
  and check if the number is prime") — ❌ *not* explicitly trained. May
  generalize with fine-tuning.
- **Multi-turn state aggregation** (e.g. "book a table" → "for how many?" →
  "four" → final booking call) — ❌ *not* explicitly trained. Requires
  fine-tuning or external state.

## 5. Special tokens (the six that matter)

FunctionGemma uses the standard Gemma turn tokens:

```
<bos> <start_of_turn>{role}  <end_of_turn>
```

…plus these FunctionGemma-specific tokens:

| Token                           | Purpose                                          |
|---------------------------------|--------------------------------------------------|
| `<start_function_declaration>`  | Opens a tool schema block in the developer turn. |
| `<end_function_declaration>`    | Closes a tool schema block.                      |
| `<start_function_call>`         | Model emits this when invoking a tool.           |
| `<end_function_call>`           | Closes a function call.                          |
| `<start_function_response>`     | Application emits this with the tool's result.   |
| `<end_function_response>`       | Closes a tool response.                          |
| `<escape>`                      | Wraps **all string values** inside declaration / call / response blocks. Needed so literal `{`, `}`, `,` inside a string aren't parsed as structure. |

`<start_function_response>` is also used as an **additional stop sequence**
for inference engines.

## 6. Roles

FunctionGemma uses three roles, not the usual `system`/`user`/`assistant`:

| Role        | Use |
|-------------|-----|
| `developer` | System/tool-declaration turn. Also used when feeding function responses back. |
| `user`      | End-user query. |
| `model`     | Model's output (tool calls and/or natural language). |

## 7. Required trigger phrase

The developer turn **must include** this exact sentence (or begin with it) to
activate function-calling behavior:

> `You are a model that can do function calling with the following functions`

Google calls this "a prompt-based trigger" — losing this phrase is a real
failure mode, not stylistic.

## 8. Wire-level prompt format (verbatim example)

A full single-call exchange looks like this, with all special tokens visible.
This is what the tokenized string actually contains — `apply_chat_template`
produces exactly this shape.

```
<bos><start_of_turn>developer
You are a model that can do function calling with the following functions<start_function_declaration>declaration:get_current_weather{description:<escape>Gets the current weather in a given location.<escape>,parameters:{properties:{location:{description:<escape>The city and state, e.g. "San Francisco, CA" or "Tokyo, JP"<escape>,type:<escape>STRING<escape>},unit:{description:<escape>The unit to return the temperature in.<escape>,enum:[<escape>celsius<escape>,<escape>fahrenheit<escape>],type:<escape>STRING<escape>}},required:[<escape>location<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration><end_of_turn>
<start_of_turn>user
Hey, what's the weather in Tokyo right now?<end_of_turn>
<start_of_turn>model
<start_function_call>call:get_current_weather{location:<escape>Tokyo, Japan<escape>}<end_function_call>
```

The application then executes the function and appends:

```
<start_function_response>response:get_current_weather{temperature:15,weather:<escape>sunny<escape>}<end_function_response>
```

…and the model continues with:

```
The current weather in Tokyo is sunny with a temperature of 15 degrees Celsius.<end_of_turn>
```

## 9. Declaring tools

Tools can be declared **two equivalent ways** — pick one per codebase.

### As a JSON schema dict

```python
weather_function_schema = {
    "type": "function",
    "function": {
        "name": "get_current_temperature",
        "description": "Gets the current temperature for a given location.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city name, e.g. San Francisco"
                }
            },
            "required": ["location"]
        }
    }
}
```

### As a raw Python function (auto-introspected)

Signature types and a Google-style docstring are enough; the processor pulls
the schema from the function object.

```python
def get_current_temperature(location: str, unit: str):
    """
    Get the current temperature at a location.

    Args:
        location: The location to get the temperature for.
        unit: The unit to return the temperature in. (choices: ["celsius", "fahrenheit"])
    """
    return 22.0
```

**Caveat:** auto-introspection struggles with nested custom classes.
For complex parameter shapes, declare JSON schema manually.

## 10. Inference — Hugging Face Transformers (verbatim reference example)

```python
from transformers import AutoProcessor, AutoModelForCausalLM
from huggingface_hub import login

login()

GEMMA_MODEL_ID = "google/functiongemma-270m-it"

processor = AutoProcessor.from_pretrained(GEMMA_MODEL_ID, device_map="auto")
model = AutoModelForCausalLM.from_pretrained(GEMMA_MODEL_ID, dtype="auto", device_map="auto")

weather_function_schema = {
    "type": "function",
    "function": {
        "name": "get_current_temperature",
        "description": "Gets the current temperature for a given location.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city name, e.g. San Francisco"
                }
            },
            "required": ["location"]
        }
    }
}

message = [
    {"role": "developer",
     "content": "You are a model that can do function calling with the following functions"},
    {"role": "user",
     "content": "What's the temperature in London?"},
]

inputs = processor.apply_chat_template(
    message,
    tools=[weather_function_schema],
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
)

out = model.generate(
    **inputs.to(model.device),
    pad_token_id=processor.eos_token_id,
    max_new_tokens=128,
)

output = processor.decode(
    out[0][len(inputs["input_ids"][0]):],
    skip_special_tokens=True,
)

print(f"Output: {output}")
# Output: <start_function_call>call:get_current_temperature{location:<escape>London<escape>}<end_function_call>
```

Note: `AutoProcessor`, not `AutoTokenizer`. The processor is what knows about
`tools=` in `apply_chat_template`.

## 11. Parsing the model's output

The raw string to parse looks like:

```
<start_function_call>call:get_current_temperature{location:<escape>London<escape>}<end_function_call>
```

Parsing needs to handle the `<escape>...<escape>` value wrapping so that
strings containing `{`, `}`, or `,` survive. Multiple calls can appear in one
response (parallel tool calls):

```
<start_function_call>call:get_weather{location:<escape>Tokyo<escape>}<end_function_call>
<start_function_call>call:get_stock_price{symbol:<escape>GOOG<escape>}<end_function_call>
```

## 12. Fine-tuning — official recipe (full SFT, TRL)

Google's fine-tuning guide uses **Hugging Face TRL's `SFTTrainer` with full
supervised fine-tuning** — not LoRA — because the model is only 270M parameters
and a full fine-tune fits comfortably on a single L4 / A100.

### Dependencies

```
%pip install torch tensorboard
%pip install transformers datasets accelerate evaluate trl protobuf sentencepiece
# Optional, on BF16 + flash-attn GPUs:
%pip install flash-attn
```

### Dataset schema

The training dataset uses HF chat messages + a top-level `tools` list per
row. The source dataset in Google's example has raw rows like:

```json
{"user_content":"What is the reimbursement limit for travel meals?","tool_name":"search_knowledge_base","tool_arguments":"{\"query\": \"travel meal reimbursement limit policy\"}"}
```

…transformed via `create_conversation` into the final training shape:

```python
def create_conversation(sample):
    return {
        "messages": [
            {"role": "developer", "content": DEFAULT_SYSTEM_MSG},
            {"role": "user", "content": sample["user_content"]},
            {"role": "assistant",
             "tool_calls": [{
                 "type": "function",
                 "function": {
                     "name": sample["tool_name"],
                     "arguments": json.loads(sample["tool_arguments"]),
                 },
             }]},
        ],
        "tools": TOOLS,
    }
```

Where `TOOLS` is a list of JSON schemas (one per function), typically built
with `transformers.utils.get_json_schema`:

```python
from transformers.utils import get_json_schema

def search_knowledge_base(query: str) -> str:
    """Search internal company documents, policies and project data.

    Args:
        query: query string
    """
    return "Internal Result"

def search_google(query: str) -> str:
    """Search public information.

    Args:
        query: query string
    """
    return "Public Result"

TOOLS = [get_json_schema(search_knowledge_base), get_json_schema(search_google)]
DEFAULT_SYSTEM_MSG = "You are a model that can do function calling with the following functions"
```

Note that the assistant turn uses **`tool_calls`** (not a raw JSON string in
`content`) and the outer dict has **`tools`**, matching HF's standard chat
schema. The chat template turns this into the on-the-wire format with special
tokens shown in section 8.

### Recommended hyperparameters

From Google's SimpleToolCalling example:

```python
from trl import SFTConfig

args = SFTConfig(
    output_dir=checkpoint_dir,
    max_length=512,
    packing=False,                       # Grouping multiple samples is disabled
    num_train_epochs=8,
    per_device_train_batch_size=4,
    gradient_checkpointing=False,        # incompatible with caching used here
    optim="adamw_torch_fused",
    logging_steps=1,
    eval_strategy="epoch",
    learning_rate=5e-5,
    fp16=True if torch_dtype == torch.float16 else False,
    bf16=True if torch_dtype == torch.bfloat16 else False,
    lr_scheduler_type="constant",
    push_to_hub=True,
    report_to="tensorboard",
)
```

### Training script core

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    dtype="auto",
    device_map="auto",
    attn_implementation="eager",
)
tokenizer = AutoTokenizer.from_pretrained(base_model)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model()
```

### Hardware

- One **NVIDIA L4 or A100** GPU is the quoted target. Bf16 supported; flash
  attention recommended but optional.
- Runs on **Google Colab** end-to-end; the cookbook notebook is linked below.
- Because the model is 270M, **LoRA is not required for fit** — full SFT is the
  official path. LoRA is still a valid option if VRAM is tight, but it's not
  what Google benchmarks against.

### Evaluation

Google's example uses an exact-substring check over generated output:

```python
def check_success_rate():
    success_count = 0
    for idx, item in enumerate(dataset["test"]):
        messages = [item["messages"][0], item["messages"][1]]
        inputs = tokenizer.apply_chat_template(
            messages, tools=TOOLS, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        out = model.generate(
            **inputs.to(model.device),
            pad_token_id=tokenizer.eos_token_id, max_new_tokens=128,
        )
        output = tokenizer.decode(
            out[0][len(inputs["input_ids"][0]):], skip_special_tokens=False,
        )
        expected_tool = item["messages"][2]["tool_calls"][0]["function"]["name"]
        other_tool = (
            "search_knowledge_base" if expected_tool == "search_google" else "search_google"
        )
        if expected_tool in output and other_tool not in output:
            success_count += 1
    print(f"Success : {success_count} / {len(dataset['test'])}")
```

For our POC we'll want stricter evaluation: parse the call, compare
`function.name` and `function.arguments` against gold, not substring match.

## 13. Key references

- Model overview: <https://ai.google.dev/gemma/docs/functiongemma>
- Model card: <https://ai.google.dev/gemma/docs/functiongemma/model_card>
- Formatting & best practices: <https://ai.google.dev/gemma/docs/functiongemma/formatting-and-best-practices>
- Function calling with HF: <https://ai.google.dev/gemma/docs/functiongemma/function-calling-with-hf>
- Full function-calling sequence: <https://ai.google.dev/gemma/docs/functiongemma/full-function-calling-sequence-with-functiongemma>
- Fine-tuning guide: <https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma>
- Cookbook repo (notebooks): <https://github.com/google-gemini/gemma-cookbook>
- Mobile Actions fine-tune notebook: <https://github.com/google-gemini/gemma-cookbook/blob/main/FunctionGemma/%5BFunctionGemma%5DFinetune_FunctionGemma_270M_for_Mobile_Actions_with_Hugging_Face.ipynb>
- Mobile Actions dataset: <https://huggingface.co/datasets/google/mobile-actions>
- SimpleToolCalling dataset: `bebechien/SimpleToolCalling` on HF Hub

## 14. Decisions this reference drove in our component docs

Changes applied to `docs/03-fine-tune-function-gemma.md` and
`docs/04-inference-server.md` after this reference was written:

1. **Base model pinned** to `google/functiongemma-270m-it` (Gemma 3 270M).
2. **Training is full SFT via TRL `SFTTrainer`**, not LoRA via Unsloth.
   Hyperparameters follow Google's SimpleToolCalling recipe exactly.
3. **Dataset format is HF chat with `tool_calls` + top-level `tools`** (see
   section 12's `create_conversation` pattern). Replaces the earlier
   `{"role":"assistant","content":"<raw JSON>"}` shape.
4. **Inference uses `AutoProcessor` + `apply_chat_template(tools=…)`** —
   no hand-written prompt template.
5. **Output parser handles the on-wire format**
   (`<start_function_call>call:NAME{k:<escape>v<escape>,…}<end_function_call>`),
   not `json.loads`. Implementation lives in `src/gemma_weather/model.py`.
6. **Developer trigger phrase is required** (section 7) and is hard-coded in
   both training data and the inference wrapper.
7. **Scope is single-turn, single-call.** Parallel and multi-step scenarios
   are explicitly deferred to v2.
8. **Date context is injected into the user turn** (`"Today is YYYY-MM-DD. "`
   prefix) rather than taught via chained calls, since FunctionGemma isn't
   trained for multi-step chaining.
