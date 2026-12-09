
import argparse
import json
import random
import time

from pathlib import Path
from collections import Counter

import torch

from datasets import Dataset

from transformers import (
    Trainer,
    TrainingArguments,
    set_seed,
)

from model_v5 import (
    load_adapter,
    verify_parameters,
)

from reward_v5 import (
    messages,
    parse_answer,
)

from predict_v5 import read_rows

from arithmetic_trace_v11 import build_trace

# Reuse the tested V6 validation callback.
from train_grpo_v6 import ValidationCallback


def parse_args():

    parser = argparse.ArgumentParser(
        description="V11 process-supervised SFT"
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path(
            "experiments/v9_mixed_grpo/best_adapter"
        ),
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("train.csv"),
    )

    parser.add_argument(
        "--validation",
        type=Path,
        default=Path("validation.csv"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/v11a_process_sft"),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
    )

    parser.add_argument("--batch", type=int, default=8)

    parser.add_argument(
        "--grad-accum",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--eval-batch",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--easy-weight",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--medium-weight",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--hard-weight",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=384,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


class DataCollator:

    def __init__(self, tokenizer):

        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features):

        max_length = max(
            len(f["input_ids"])
            for f in features
        )

        input_ids = []
        attention_masks = []
        labels = []

        for f in features:

            padding = (
                max_length - len(f["input_ids"])
            )

            input_ids.append(
                f["input_ids"]
                + [self.pad_token_id] * padding
            )

            attention_masks.append(
                f["attention_mask"]
                + [0] * padding
            )

            labels.append(
                f["labels"]
                + [-100] * padding
            )

        return {

            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),

            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),

            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
        }


def prepare_dataset(args, tokenizer):

    rows = read_rows(args.data)

    rng = random.Random(args.seed)

    weights = {
        "easy": args.easy_weight,
        "medium": args.medium_weight,
        "hard": args.hard_weight,
    }

    samples = []
    saved_traces = []

    target_counts = Counter()
    difficulty_counts = Counter()

    completion_lengths = []

    for row in rows:

        expression = row["expression"]

        answer = int(row["answer"])

        difficulty = row["difficulty"]

        # Verify the original expression and label.
        process_trace = build_trace(
            expression,
            answer,
        )

        # Choose the training target.
        if difficulty == "hard":

            use_process = True

        elif difficulty == "medium":

            use_process = rng.random() < 0.5

        else:

            use_process = False

        if use_process:

            target = process_trace

            target_type = "process"

        else:

            target = f"FINAL: {answer}"

            target_type = "answer_only"

        # Preserve our strongest reasoning prompt.
        prompt = messages(
            expression,
            mode="reasoning",
        )

        prompt_ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
        )

        full_ids = tokenizer.apply_chat_template(
            prompt + [
                {
                    "role": "assistant",
                    "content": target,
                }
            ],
            tokenize=True,
            add_generation_prompt=False,
        )

        if full_ids[:len(prompt_ids)] != prompt_ids:

            raise RuntimeError(
                "Prompt tokenization mismatch."
            )

        completion_length = (
            len(full_ids) - len(prompt_ids)
        )

        # Fall back to a compact calculation if
        # the full carry trace exceeds 128 tokens.
        if completion_length > 128:

            compact_lines = [
                line
                for line in target.splitlines()
                if "; digit " not in line
            ]

            target = "\n".join(compact_lines)

            full_ids = tokenizer.apply_chat_template(
                prompt + [
                    {
                        "role": "assistant",
                        "content": target,
                    }
                ],
                tokenize=True,
                add_generation_prompt=False,
            )

            completion_length = (
                len(full_ids) - len(prompt_ids)
            )

        if full_ids[:len(prompt_ids)] != prompt_ids:

            raise RuntimeError(
                "Compact prompt tokenization mismatch."
            )

        if completion_length > 128:

            raise ValueError(
                f"Trace exceeds 128 tokens: "
                f"{expression}"
            )

        if len(full_ids) > args.max_length:

            raise ValueError(
                f"Sequence too long: {expression}"
            )

        if parse_answer(target) != answer:

            raise ValueError(
                f"Invalid target: {expression}"
            )

        labels = (
            [-100] * len(prompt_ids)
            + full_ids[len(prompt_ids):]
        )

        sample = {

            "input_ids": full_ids,

            "attention_mask": [
                1
            ] * len(full_ids),

            "labels": labels,
        }

        for _ in range(weights[difficulty]):

            samples.append(sample.copy())

            target_counts[target_type] += 1

            difficulty_counts[difficulty] += 1

            completion_lengths.append(
                completion_length
            )

        saved_traces.append({

            "id": row["id"],

            "expression": expression,

            "difficulty": difficulty,

            "answer": answer,

            "target_type": target_type,

            "completion_tokens": completion_length,

            "target": target,
        })

    rng.shuffle(samples)

    with (
        args.output / "training_traces.jsonl"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        for record in saved_traces:

            f.write(
                json.dumps(record) + "\n"
            )

    stats = {

        "original_questions": len(rows),

        "weighted_entries": len(samples),

        "target_counts": dict(target_counts),

        "difficulty_counts": dict(
            difficulty_counts
        ),

        "mean_target_tokens": (
            sum(completion_lengths)
            / len(completion_lengths)
        ),

        "max_target_tokens": max(
            completion_lengths
        ),
    }

    (args.output / "sampling_stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    print("\nTraining dataset statistics:")

    print(json.dumps(stats, indent=2))

    return Dataset.from_list(samples)


def train(args):

    if args.output.exists() and any(
        args.output.iterdir()
    ):

        raise FileExistsError(
            f"Output directory is not empty: "
            f"{args.output}"
        )

    if (
        args.data.resolve()
        == args.validation.resolve()
    ):

        raise ValueError(
            "Training and validation must differ."
        )

    if min(
        args.easy_weight,
        args.medium_weight,
        args.hard_weight,
    ) < 1:

        raise ValueError(
            "Difficulty weights must be positive."
        )

    if args.data.resolve() != Path(
        "train.csv"
    ).resolve():

        raise ValueError(
            "V11 trace generation must use train.csv."
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(args.seed)

    model, tokenizer, bf16 = load_adapter(
        args.adapter,
        trainable=True,
    )

    trainable = verify_parameters(model)

    tokenizer.padding_side = "right"

    model.config.use_cache = False

    train_dataset = prepare_dataset(
        args,
        tokenizer,
    )

    validation_rows = read_rows(
        args.validation
    )

    validation_callback = ValidationCallback(
        args=args,
        tokenizer=tokenizer,
        validation_rows=validation_rows,
    )

    config = TrainingArguments(

        output_dir=str(
            args.output / "trainer"
        ),

        num_train_epochs=args.epochs,

        max_steps=args.max_steps,

        per_device_train_batch_size=args.batch,

        gradient_accumulation_steps=args.grad_accum,

        learning_rate=args.lr,

        lr_scheduler_type="cosine",

        warmup_ratio=0.05,

        optim="adamw_torch",

        weight_decay=0.0,

        max_grad_norm=1.0,

        bf16=bf16,

        fp16=not bf16,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        logging_steps=10,

        save_strategy="no",

        eval_strategy="no",

        report_to="none",

        remove_unused_columns=False,

        dataloader_num_workers=0,

        seed=args.seed,

        data_seed=args.seed,
    )

    trainer = Trainer(

        model=model,

        args=config,

        train_dataset=train_dataset,

        data_collator=DataCollator(
            tokenizer
        ),

        processing_class=tokenizer,

        callbacks=[
            validation_callback
        ],
    )

    experiment_config = {

        key: str(value)
        if isinstance(value, Path)
        else value

        for key, value in vars(args).items()
    }

    experiment_config.update({

        "method": "Process-supervised SFT",

        "trainable_parameters": trainable,

        "training_prompt_mode": "reasoning",

        "validation_prompt_mode": "reasoning",

        "inference_uses_trace_generator": False,
    })

    (args.output / "config.json").write_text(
        json.dumps(
            experiment_config,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nStarting V11a process SFT")

    torch.cuda.reset_peak_memory_stats()

    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    final_adapter = (
        args.output / "final_adapter"
    )

    trainer.save_model(
        str(final_adapter)
    )

    tokenizer.padding_side = "left"

    tokenizer.save_pretrained(
        str(final_adapter)
    )

    (args.output / "history.json").write_text(
        json.dumps(
            trainer.state.log_history,
            indent=2,
        ),
        encoding="utf-8",
    )

    stats = {

        "method": "Process-supervised SFT",

        "initial_adapter": str(args.adapter),

        "trainable_parameters": trainable,

        "completed_steps": trainer.state.global_step,

        "completed_epochs": trainer.state.epoch,

        "learning_rate": args.lr,

        "best_accuracy": (
            validation_callback.best_accuracy
        ),

        "best_step": (
            validation_callback.best_step
        ),

        "best_metrics": (
            validation_callback.best_metrics
        ),

        "seconds_including_validation": elapsed,

        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated()
            / 2**30
        ),
    }

    (args.output / "stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    print("\nV11a training completed.")

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":

    train(parse_args())
