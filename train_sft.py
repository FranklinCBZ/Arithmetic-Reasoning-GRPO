
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    Trainer,
    TrainingArguments,
    set_seed,
)

from baseline import load_base, CAP
from reward import messages


# ============================================================
# Configuration
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="LoRA supervised fine-tuning for arithmetic"
    )

    parser.add_argument(
        "--data", type=Path,
        default=Path("train.csv")
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("experiments/v4a_sft")
    )
    parser.add_argument("--rank", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


# ============================================================
# Dataset preparation
# ============================================================

def prepare_dataset(data_path, tokenizer, max_length):

    with open(data_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    samples = []

    for row in rows:

        expression = row["expression"]
        answer = int(row["answer"])

        # Preserve the official prompt template
        prompt_messages = messages(expression)

        # Only use the provided training answer
        full_messages = prompt_messages + [
            {
                "role": "assistant",
                "content": f"FINAL: {answer}"
            }
        ]

        # Tokenize the prompt separately
        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )

        # Tokenize the full conversation
        full_ids = tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
        )

        # Verify that the prompt is an exact prefix
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(
                "Prompt tokenization does not match "
                "the full conversation."
            )

        if len(full_ids) > max_length:
            raise ValueError(
                f"Sequence exceeds max_length: "
                f"{len(full_ids)} > {max_length}"
            )

        # Mask prompt tokens so that loss is calculated
        # only on the assistant's answer.
        labels = (
            [-100] * len(prompt_ids)
            + full_ids[len(prompt_ids):]
        )

        samples.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })

    dataset = Dataset.from_list(samples)

    print(f"Training samples: {len(dataset):,}")

    lengths = [
        len(sample["input_ids"])
        for sample in samples
    ]

    print(f"Min sequence length: {min(lengths)}")
    print(f"Max sequence length: {max(lengths)}")
    print(f"Mean sequence length: "
          f"{sum(lengths) / len(lengths):.2f}")

    return dataset


# ============================================================
# Dynamic padding
# ============================================================

class SFTDataCollator:

    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features):

        max_length = max(
            len(feature["input_ids"])
            for feature in features
        )

        # Pad to a multiple of 8 for GPU efficiency
        max_length = ((max_length + 7) // 8) * 8

        input_ids = []
        attention_mask = []
        labels = []

        for feature in features:

            padding = max_length - len(
                feature["input_ids"]
            )

            input_ids.append(
                feature["input_ids"]
                + [self.pad_token_id] * padding
            )

            attention_mask.append(
                feature["attention_mask"]
                + [0] * padding
            )

            labels.append(
                feature["labels"]
                + [-100] * padding
            )

        return {
            "input_ids": torch.tensor(
                input_ids, dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(
                labels, dtype=torch.long
            ),
        }


# ============================================================
# Main training function
# ============================================================

def train(args):

    set_seed(args.seed)

    args.output.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("V4a: Supervised Fine-Tuning")
    print("=" * 60)

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --------------------------------------------------------
    # Load the official frozen base model
    # --------------------------------------------------------

    model, tokenizer, bf16 = load_base()

    tokenizer.padding_side = "right"
    model.config.use_cache = False

    print(f"BF16 enabled: {bf16}")

    # --------------------------------------------------------
    # Configure LoRA
    # --------------------------------------------------------

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=2 * args.rank,
        target_modules=[
            "q_proj",
            "v_proj",
        ],
        lora_dropout=args.dropout,
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    # Keep trainable adapters in FP32
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(f"Total parameters: {total_parameters:,}")

    print(
        f"Parameter budget utilization: "
        f"{100 * trainable_parameters / CAP:.2f}%"
    )

    assert 0 < trainable_parameters <= CAP, (
        "Trainable parameter limit exceeded."
    )

    # --------------------------------------------------------
    # Prepare training dataset
    # --------------------------------------------------------

    train_dataset = prepare_dataset(
        args.data,
        tokenizer,
        args.max_length,
    )

    collator = SFTDataCollator(tokenizer)

    # --------------------------------------------------------
    # Training configuration
    # --------------------------------------------------------

    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),

        num_train_epochs=args.epochs,

        per_device_train_batch_size=args.batch,

        gradient_accumulation_steps=args.grad_accum,

        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,

        optim="adamw_torch",
        weight_decay=0.01,
        max_grad_norm=1.0,

        bf16=bf16,
        fp16=not bf16,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        logging_strategy="steps",
        logging_steps=5,

        save_strategy="epoch",

        report_to="none",

        dataloader_num_workers=0,
        remove_unused_columns=False,

        seed=args.seed,
        data_seed=args.seed,
    )

    # --------------------------------------------------------
    # Initialize Trainer
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    # --------------------------------------------------------
    # Start training
    # --------------------------------------------------------

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    # --------------------------------------------------------
    # Save final adapter
    # --------------------------------------------------------

    adapter_path = args.output / "adapter"

    trainer.save_model(str(adapter_path))

    tokenizer.padding_side = "left"
    tokenizer.save_pretrained(str(adapter_path))

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_path = args.output / "history.json"

    history_path.write_text(
        json.dumps(
            trainer.state.log_history,
            indent=2
        ),
        encoding="utf-8",
    )

    stats = {
        "method": "SFT",
        "rank": args.rank,
        "lora_alpha": 2 * args.rank,
        "lora_dropout": args.dropout,
        "trainable_parameters": trainable_parameters,
        "training_samples": len(train_dataset),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch,
        "gradient_accumulation": args.grad_accum,
        "effective_batch_size": (
            args.batch * args.grad_accum
        ),
        "seconds": elapsed,
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated() / 2**30
        ),
        "gpu": torch.cuda.get_device_name(0),
        "seed": args.seed,
    }

    (args.output / "stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    # Save exact experiment configuration
    config = {
        key: str(value)
        if isinstance(value, Path)
        else value
        for key, value in vars(args).items()
    }

    (args.output / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("SFT training completed")
    print("=" * 60)
    print(json.dumps(stats, indent=2))
    print(f"Adapter saved to: {adapter_path}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
