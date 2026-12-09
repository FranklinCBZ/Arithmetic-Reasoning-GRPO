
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
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from model_v5 import (
    load_adapter,
    verify_parameters,
)

from reward_v13 import (
    messages,
    parse_answer,
)

from predict_v13 import (
    evaluate,
    read_rows,
    print_metrics,
    save_predictions,
)

from arithmetic_trace_v13 import (
    build_trace,
    TRACE_STYLES,
)

from train_sft_v11 import DataCollator


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="V12 terse FOIL scratchpad SFT"
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path(
            "experiments/v12a_foil_sft/best_adapter"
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
        default=Path(
            "experiments/v13_regrouping_sft"
        ),
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=150,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-6,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
    )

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
        default=10,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=384,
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
        "--prepare-only",
        action="store_true",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


# ============================================================
# 2. Utility functions
# ============================================================

def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def save_adapter(model, tokenizer, path):

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_pretrained(str(path))

    old_padding = tokenizer.padding_side

    try:

        tokenizer.padding_side = "left"

        tokenizer.save_pretrained(
            str(path)
        )

    finally:

        tokenizer.padding_side = old_padding


# ============================================================
# 3. Dataset construction
# ============================================================

def prepare_dataset(args, tokenizer):

    rows = read_rows(args.data)

    if len(rows) != 1800:

        raise ValueError(
            f"Expected 1800 training rows, "
            f"got {len(rows)}."
        )

    ids = {
        str(row["id"])
        for row in rows
    }

    if len(ids) != len(rows):

        raise ValueError(
            "Duplicate training IDs."
        )

    weights = {

        "easy": args.easy_weight,

        "medium": args.medium_weight,

        "hard": args.hard_weight,
    }

    samples = []
    traces = []

    lengths = []
    weighted_lengths = []

    difficulty_counts = Counter()

    style_counts = Counter()

    weighted_style_counts = Counter()

    for row in rows:

        expression = row["expression"]

        answer = int(row["answer"])

        difficulty = row["difficulty"]

        prompt = messages(

            expression,

            mode="regrouping",
        )

        prompt_ids = tokenizer.apply_chat_template(

            prompt,

            tokenize=True,

            add_generation_prompt=True,
        )

        selected = None

        # ----------------------------------------------------
        # Select the richest trace within the token budget.
        # ----------------------------------------------------

        for style in TRACE_STYLES:

            target = build_trace(

                expression,

                answer,

                style=style,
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
                    f"Prompt prefix mismatch: {expression}"
                )

            completion_length = (

                len(full_ids)

                - len(prompt_ids)
            )

            if (
                completion_length <= 128

                and len(full_ids) <= args.max_length
            ):

                selected = {

                    "style": style,

                    "target": target,

                    "full_ids": full_ids,

                    "completion_length": (
                        completion_length
                    ),
                }

                break

        if selected is None:

            raise ValueError(

                f"No trace fits the token budget: "

                f"{expression}"
            )

        target = selected["target"]

        full_ids = selected["full_ids"]

        style = selected["style"]

        completion_length = selected[
            "completion_length"
        ]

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

            "attention_mask": (
                [1] * len(full_ids)
            ),

            "labels": labels,
        }

        lengths.append(completion_length)

        style_counts[style] += 1

        for _ in range(weights[difficulty]):

            samples.append(sample.copy())

            difficulty_counts[difficulty] += 1

            weighted_style_counts[style] += 1

            weighted_lengths.append(
                completion_length
            )

        traces.append({

            "id": row["id"],

            "expression": expression,

            "difficulty": difficulty,

            "answer": answer,

            "target": target,

            "trace_style": style,

            "completion_tokens": completion_length,
        })

    # --------------------------------------------------------
    # Save all training targets.
    # --------------------------------------------------------

    with (
        args.output / "training_traces.jsonl"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        for trace in traces:

            f.write(
                json.dumps(trace) + "\n"
            )

    stats = {

        "original_questions": len(rows),

        "weighted_entries": len(samples),

        "difficulty_counts": dict(
            difficulty_counts
        ),

        "trace_style_counts": dict(
            style_counts
        ),

        "weighted_trace_style_counts": dict(
            weighted_style_counts
        ),

        "training_prompt": "regrouping",

        "mean_target_tokens": (
            sum(lengths) / len(lengths)
        ),

        "max_target_tokens": max(lengths),

        "min_target_tokens": min(lengths),

        "weighted_mean_target_tokens": (

            sum(weighted_lengths)

            / len(weighted_lengths)
        ),

        "overlength_count": 0,
    }

    save_json(

        args.output / "sampling_stats.json",

        stats,
    )

    print("\n" + "=" * 65)

    print("V13 TRAINING DATASET STATISTICS")

    print("=" * 65)

    print(json.dumps(stats, indent=2))

    random.Random(
        args.seed
    ).shuffle(samples)

    return Dataset.from_list(samples)



# ============================================================
# 4. Dual-prompt validation
# ============================================================

class ValidationCallback(TrainerCallback):

    def __init__(
        self,
        args,
        tokenizer,
        rows,
    ):

        self.args = args
        self.tokenizer = tokenizer
        self.rows = rows

        self.modes = (
            "reasoning",
            "regrouping",
        )

        self.best_accuracy = -1.0
        self.best_step = None
        self.best_prompt = None
        self.best_metrics = None

        self.best_by_prompt = {

            mode: -1.0

            for mode in self.modes
        }

        self.best_trained_foil = -1.0

        self.best_trained_foil_step = None

        self.history = []

        self.no_improvement = 0

        self.last_step = None

    def validate(
        self,
        model,
        state,
        control,
    ):

        step = state.global_step

        if step == self.last_step:

            return control

        self.last_step = step

        improved = False

        results = {}

        print("\n" + "=" * 65)

        print(f"V12 VALIDATION AT STEP {step}")

        print("=" * 65)

        for mode in self.modes:

            print(f"\nPrompt: {mode}")

            with torch.random.fork_rng(
                devices=[
                    torch.cuda.current_device()
                ]
            ):

                metrics, predictions, traces = evaluate(

                    model=model,

                    tokenizer=self.tokenizer,

                    rows=self.rows,

                    batch_size=self.args.eval_batch,

                    prompt_mode=mode,

                    max_new_tokens=128,
                )

            print_metrics(metrics)

            results[mode] = metrics.copy()

            accuracy = metrics["all"]

            # Best checkpoint for each prompt.

            if accuracy > self.best_by_prompt[mode]:

                self.best_by_prompt[mode] = accuracy

                improved = True

                save_adapter(

                    model,

                    self.tokenizer,

                    self.args.output
                    / f"best_adapter_{mode}",
                )

                save_predictions(

                    self.args.output
                    / f"best_validation_{mode}.csv",

                    predictions,

                    traces,

                    metrics,
                )

                save_json(

                    self.args.output
                    / f"best_metrics_{mode}.json",

                    {

                        "step": step,

                        "prompt_mode": mode,

                        "metrics": metrics,
                    },
                )

            # Best trained FOIL checkpoint,
            # excluding the untrained starting adapter.

            if (
                mode == "foil"

                and step > 0

                and accuracy > self.best_trained_foil
            ):

                self.best_trained_foil = accuracy

                self.best_trained_foil_step = step

                save_adapter(

                    model,

                    self.tokenizer,

                    self.args.output
                    / "best_trained_foil",
                )

                save_predictions(

                    self.args.output
                    / "best_trained_foil_validation.csv",

                    predictions,

                    traces,

                    metrics,
                )

            # Global best across both fixed prompts.

            if accuracy > self.best_accuracy:

                self.best_accuracy = accuracy

                self.best_step = step

                self.best_prompt = mode

                self.best_metrics = metrics.copy()

                improved = True

                save_adapter(

                    model,

                    self.tokenizer,

                    self.args.output
                    / "best_adapter",
                )

                save_predictions(

                    self.args.output
                    / "best_validation.csv",

                    predictions,

                    traces,

                    metrics,
                )

                save_json(

                    self.args.output
                    / "best_metrics.json",

                    {

                        "best_step": step,

                        "best_accuracy": accuracy,

                        "prompt_mode": mode,

                        "max_new_tokens": 128,

                        "metrics": metrics,
                    },
                )

                print(
                    f"\nNew global best: "
                    f"{accuracy:.2%}"
                )

        self.history.append({
            "step": step,
            "epoch": float(state.epoch or 0),
            "reasoning": results["reasoning"],
            "regrouping": results["regrouping"],
            "best_accuracy_so_far": self.best_accuracy,
            "best_prompt_so_far": self.best_prompt,
        })

        save_json(

            self.args.output
            / "validation_history.json",

            self.history,
        )

        if improved:

            self.no_improvement = 0

        else:

            self.no_improvement += 1

        print("\nBest validation results:")

        for mode, score in (
            self.best_by_prompt.items()
        ):

            print(f"{mode}: {score:.2%}")

        print(
            f"Global best: "
            f"{self.best_accuracy:.2%}"
        )

        print(
            f"Best prompt: "
            f"{self.best_prompt}"
        )

        print(
            f"No improvement count: "
            f"{self.no_improvement}"
        )

        # Continue if either prompt is improving,
        # even if the global 94% benchmark is not
        # yet exceeded.

        if (
            self.args.patience > 0

            and self.no_improvement
            >= self.args.patience
        ):

            print("\nEarly stopping triggered.")

            control.should_training_stop = True

        return control

    def on_train_begin(
        self,
        args,
        state,
        control,
        **kwargs,
    ):

        return self.validate(
            kwargs["model"],
            state,
            control,
        )

    def on_step_end(
        self,
        args,
        state,
        control,
        **kwargs,
    ):

        if (
            state.global_step > 0

            and state.global_step
            % self.args.eval_every == 0
        ):

            return self.validate(
                kwargs["model"],
                state,
                control,
            )

        return control

    def on_train_end(
        self,
        args,
        state,
        control,
        **kwargs,
    ):

        return self.validate(
            kwargs["model"],
            state,
            control,
        )


# ============================================================
# 5. Main training function
# ============================================================

def train(args):

    if args.data.resolve() != Path(
        "train.csv"
    ).resolve():

        raise ValueError(
            "V12 trace generation must use train.csv."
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

        args.batch,

        args.grad_accum,

        args.eval_every,

        args.steps,

    ) < 1:

        raise ValueError(
            "Invalid positive integer argument."
        )

    if args.lr <= 0:

        raise ValueError(
            "Learning rate must be positive."
        )

    if args.output.exists() and any(
        args.output.iterdir()
    ):

        raise FileExistsError(
            f"Output directory is not empty: "
            f"{args.output}"
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(args.seed)

    print("=" * 65)

    print("V12a: Terse FOIL Scratchpad SFT")

    print("=" * 65)

    model, tokenizer, bf16 = load_adapter(

        args.adapter,

        trainable=True,
    )

    trainable = verify_parameters(model)

    if trainable != 946176:

        raise ValueError(
            f"Unexpected parameter count: {trainable}"
        )

    tokenizer.padding_side = "right"

    model.config.use_cache = False

    train_dataset = prepare_dataset(
        args,
        tokenizer,
    )

    if args.prepare_only:

        print(
            "\nDataset preparation completed. "
            "No model training performed."
        )

        return

    validation_rows = read_rows(
        args.validation
    )

    if not validation_rows:

        raise ValueError(
            "Validation dataset is empty."
        )

    callback = ValidationCallback(

        args=args,

        tokenizer=tokenizer,

        rows=validation_rows,
    )

    # ========================================================
    # Training configuration
    # ========================================================

    config = TrainingArguments(

        output_dir=str(
            args.output / "trainer"
        ),

        max_steps=args.steps,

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
            "use_reentrant": False,
        },

        logging_steps=5,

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

        data_collator=DataCollator(tokenizer),

        processing_class=tokenizer,

        callbacks=[callback],
    )

    experiment_config = {

        key: str(value)

        if isinstance(value, Path)

        else value

        for key, value in vars(args).items()
    }

    experiment_config.update({

        "method": "Terse FOIL scratchpad SFT",

        "trainable_parameters": trainable,

        "training_prompt": "foil",

        "validation_prompts": [
            "reasoning",
            "foil",
        ],

        "inference_uses_trace_generator": False,
    })

    save_json(

        args.output / "config.json",

        experiment_config,
    )

    print("\nStarting V12a SFT")

    torch.cuda.reset_peak_memory_stats()

    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    save_adapter(

        model,

        tokenizer,

        args.output / "final_adapter",
    )

    save_json(

        args.output / "history.json",

        trainer.state.log_history,
    )

    stats = {

        "method": "Terse FOIL scratchpad SFT",

        "initial_adapter": str(args.adapter),

        "trainable_parameters": trainable,

        "requested_steps": args.steps,

        "completed_steps": trainer.state.global_step,

        "learning_rate": args.lr,

        "best_accuracy": callback.best_accuracy,

        "best_step": callback.best_step,

        "best_prompt": callback.best_prompt,

        "best_metrics": callback.best_metrics,

        "best_by_prompt": callback.best_by_prompt,

        "best_trained_foil": (
            callback.best_trained_foil
        ),

        "best_trained_foil_step": (
            callback.best_trained_foil_step
        ),

        "seconds_including_validation": elapsed,

        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated()
            / 2**30
        ),

        "seed": args.seed,
    }

    save_json(

        args.output / "stats.json",

        stats,
    )

    print("\n" + "=" * 65)

    print("V12a TRAINING COMPLETED")

    print("=" * 65)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":

    train(parse_args())
