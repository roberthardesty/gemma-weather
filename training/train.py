"""SFT training entrypoint for FunctionGemma on the forecast tool surface.

Implements docs/03 §"Training script". Requires a GPU with bf16 support
(L4/A100 class) and the ``[train]`` extras from ``pyproject.toml``.

Usage::

    python -m training.train \
        --dataset-dir training/dataset \
        --output-dir training/adapters/v1

Status: **scaffold** — the code below mirrors Google's recipe from the
reference doc (section 12). It is runnable on a GPU host after
``pip install -e '.[train]'``. It is intentionally not exercised by the unit
tests because that would require downloading the base model and a GPU.
"""
from __future__ import annotations

import argparse
from pathlib import Path

BASE_MODEL_DEFAULT = "google/functiongemma-270m-it"


def train(
    *,
    dataset_dir: Path,
    output_dir: Path,
    base_model: str = BASE_MODEL_DEFAULT,
    num_train_epochs: int = 8,
    per_device_train_batch_size: int = 4,
    learning_rate: float = 5e-5,
    max_length: int = 512,
) -> None:
    """Run full SFT and write the fine-tuned model to ``output_dir``.

    Imports heavy dependencies (``torch``, ``transformers``, ``trl``,
    ``datasets``) lazily so the training module can be imported in CPU-only
    environments without pulling them in.
    """
    import torch  # noqa: F401 — needed for dtype checks below.
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype="auto",
        device_map="auto",
        attn_implementation="eager",
    )

    train_ds = load_dataset(
        "json", data_files=str(dataset_dir / "train.jsonl")
    )["train"]
    eval_ds = load_dataset(
        "json", data_files=str(dataset_dir / "eval.jsonl")
    )["train"]

    args = SFTConfig(
        output_dir=str(output_dir),
        max_length=max_length,
        packing=False,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_checkpointing=False,
        optim="adamw_torch_fused",
        logging_steps=1,
        eval_strategy="epoch",
        learning_rate=learning_rate,
        fp16=(model.dtype == torch.float16),
        bf16=(model.dtype == torch.bfloat16),
        lr_scheduler_type="constant",
        report_to="tensorboard",
        push_to_hub=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=Path("training/dataset"))
    p.add_argument(
        "--output-dir", type=Path, default=Path("training/adapters/v1")
    )
    p.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-length", type=int, default=512)
    args = p.parse_args(argv)

    train(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        base_model=args.base_model,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
