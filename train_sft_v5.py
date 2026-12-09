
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

from model_v5 import create_model, LORA_CONFIGS
from reward_v5 import messages

from predict_v5 import (
    evaluate,
    read_rows,
    print_metrics,
    save_predictions,
)

from train_sft import SFTDataCollator


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="V5 difficulty-weighted mixed-rank SFT"
    )

    # Dataset paths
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
        default=Path("experiments/v5a_sft"),
    )

    # LoRA architecture
    parser.add_argument(
        "--architecture",
        choices=list(LORA_CONFIGS),
        default="mixed",
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.05,
    )

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)

    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)

    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
    )

    # Difficulty weighting
    parser.add_argument("--easy-weight", type=int, default=1)
    parser.add_argument("--medium-weight", type=int, default=2)
    parser.add_argument("--hard-weight", type=int, default=3)

    # Validation configuration
    parser.add_argument(
        "--eval-batch",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--eval-prompt",
        choices=["direct", "reasoning"],
        default="reasoning",
    )

    parser.add_argument(
        "--eval-max-new-tokens",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=6,
    )

    # Smoke testing
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
    )

    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


# ============================================================
# 2. Validate arguments
# ============================================================

def validate_args(args):

    if not args.data.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {args.data}"
        )

    if not args.validation.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {args.validation}"
        )

    if args.data.resolve() == args.validation.resolve():
        raise ValueError(
            "Training and validation files must differ."
        )

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output}"
        )

    if min(
        args.easy_weight,
        args.medium_weight,
        args.hard_weight,
        args.eval_every,
        args.batch,
        args.eval_batch,
        args.grad_accum,
        args.epochs,
        args.max_length,
    ) < 1:

        raise ValueError(
            "Weights, batch sizes, lengths and epochs "
            "must be positive."
        )

    if not 1 <= args.eval_max_new_tokens <= 128:
        raise ValueError(
            "Inference must use at most 128 new tokens."
        )

    if args.lr <= 0:
        raise ValueError(
            "Learning rate must be positive."
        )

    if not 0 <= args.dropout < 1:
        raise ValueError(
            "Dropout must be between 0 and 1."
        )


# ============================================================
# 3. Difficulty-weighted training dataset
# ============================================================

def prepare_dataset(args, tokenizer):

    rows = read_rows(args.data)

    weights = {
        "easy": args.easy_weight,
        "medium": args.medium_weight,
        "hard": args.hard_weight,
    }

    original_counts = Counter(
        row["difficulty"] for row in rows
    )

    samples = []
    weighted_counts = Counter()

    for row in rows:

        difficulty = row["difficulty"]
        expression = row["expression"]
        answer = int(row["answer"])

        # ----------------------------------------------------
        # Keep the DIRECT prompt for answer-only SFT.
        # Only the provided training answer is used.
        # ----------------------------------------------------

        prompt = messages(
            expression,
            mode="direct",
        )

        conversation = prompt + [
            {
                "role": "assistant",
                "content": f"FINAL: {answer}",
            }
        ]

        prompt_ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
        )

        full_ids = tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=False,
        )

        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise RuntimeError(
                "Prompt tokenization prefix mismatch."
            )

        if len(full_ids) > args.max_length:
            raise ValueError(
                f"Sequence length {len(full_ids)} "
                f"exceeds limit {args.max_length}."
            )

        # Assistant-only supervision
        labels = (
            [-100] * len(prompt_ids)
            + full_ids[len(prompt_ids):]
        )

        sample = {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }

        # Repeat existing questions according to difficulty.
        # No new questions or labels are generated.

        for _ in range(weights[difficulty]):

            samples.append(sample.copy())
            weighted_counts[difficulty] += 1

    random.Random(args.seed).shuffle(samples)

    print("\nOriginal training distribution:")

    for difficulty in ("easy", "medium", "hard"):

        print(
            f"{difficulty:8s}: "
            f"{original_counts[difficulty]:,}"
        )

    print("\nWeighted training distribution:")

    for difficulty in ("easy", "medium", "hard"):

        count = weighted_counts[difficulty]

        print(
            f"{difficulty:8s}: "
            f"{count:,} ({count / len(samples):.2%})"
        )

    print(f"\nOriginal training rows: {len(rows):,}")
    print(f"Weighted training entries: {len(samples):,}")

    return Dataset.from_list(samples)


# ============================================================
# 4. Validation and best-checkpoint callback
# ============================================================

class ValidationCallback(TrainerCallback):

    def __init__(
        self,
        args,
        tokenizer,
        validation_rows,
    ):

        self.args = args
        self.tokenizer = tokenizer
        self.validation_rows = validation_rows

        self.best_accuracy = -1.0
        self.best_epoch = None
        self.best_step = None

        self.best_metrics = None

        self.no_improvement = 0
        self.history = []

        self.last_evaluated_step = None

    def run_validation(self, model, state, control):

        # Avoid evaluating the same checkpoint twice.
        if self.last_evaluated_step == state.global_step:
            return control

        self.last_evaluated_step = state.global_step

        epoch = float(state.epoch or 0)

        print("\n" + "=" * 65)
        print(f"Validation at epoch {epoch:.2f}")
        print(f"Optimizer step: {state.global_step}")
        print(f"Prompt mode: {self.args.eval_prompt}")
        print(
            f"Max new tokens: "
            f"{self.args.eval_max_new_tokens}"
        )
        print("=" * 65)

        # ----------------------------------------------------
        # UPDATED:
        # Validate using reasoning prompt and 128 tokens
        # by default.
        # ----------------------------------------------------

        metrics, predictions, traces = evaluate(
            model=model,
            tokenizer=self.tokenizer,
            rows=self.validation_rows,
            batch_size=self.args.eval_batch,
            prompt_mode=self.args.eval_prompt,
            max_new_tokens=self.args.eval_max_new_tokens,
        )

        print_metrics(metrics)

        accuracy = metrics["all"]

        record = {
            "epoch": epoch,
            "step": state.global_step,
            "prompt_mode": self.args.eval_prompt,
            "max_new_tokens": self.args.eval_max_new_tokens,
            **metrics,
        }

        self.history.append(record)

        history_path = (
            self.args.output
            / "validation_history.json"
        )

        history_path.write_text(
            json.dumps(self.history, indent=2),
            encoding="utf-8",
        )

        # ----------------------------------------------------
        # Save the best validation checkpoint
        # ----------------------------------------------------

        if accuracy > self.best_accuracy:

            self.best_accuracy = accuracy
            self.best_epoch = epoch
            self.best_step = state.global_step

            self.best_metrics = metrics.copy()

            self.no_improvement = 0

            adapter_path = (
                self.args.output
                / "best_adapter"
            )

            adapter_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            model.save_pretrained(
                str(adapter_path)
            )

            old_padding_side = self.tokenizer.padding_side

            try:

                self.tokenizer.padding_side = "left"

                self.tokenizer.save_pretrained(
                    str(adapter_path)
                )

            finally:

                self.tokenizer.padding_side = old_padding_side

            # Save predictions and actual completions
            # from the best checkpoint.

            save_predictions(
                self.args.output / "best_validation.csv",
                predictions,
                traces,
                metrics,
            )

            best_stats = {
                "best_accuracy": accuracy,
                "best_epoch": epoch,
                "best_step": state.global_step,

                "prompt_mode": self.args.eval_prompt,

                "max_new_tokens": (
                    self.args.eval_max_new_tokens
                ),

                "metrics": metrics,
            }

            (
                self.args.output
                / "best_metrics.json"
            ).write_text(
                json.dumps(best_stats, indent=2),
                encoding="utf-8",
            )

            print("\n" + "-" * 50)
            print(
                f"New best validation accuracy: "
                f"{accuracy:.2%}"
            )
            print(f"Best epoch: {epoch:.2f}")
            print(f"Adapter saved to: {adapter_path}")
            print("-" * 50)

        else:

            self.no_improvement += 1

            print(
                f"\nNo improvement for "
                f"{self.no_improvement} evaluations."
            )

            print(
                f"Best accuracy remains: "
                f"{self.best_accuracy:.2%}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            self.args.patience > 0
            and self.no_improvement >= self.args.patience
        ):

            print("\nEarly stopping triggered.")

            control.should_training_stop = True

        return control

    def on_epoch_end(
        self,
        args,
        state,
        control,
        **kwargs,
    ):

        epoch = float(state.epoch or 0)

        # Validate at the requested completed-epoch interval.
        completed_epoch = round(epoch)

        if (
            abs(epoch - completed_epoch) < 1e-4
            and completed_epoch > 0
            and completed_epoch % self.args.eval_every == 0
        ):

            return self.run_validation(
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

        # Also supports partial-epoch smoke tests.
        return self.run_validation(
            kwargs["model"],
            state,
            control,
        )


# ============================================================
# 5. Main training function
# ============================================================

def train(args):

    validate_args(args)

    set_seed(args.seed)

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("V5a: Research-Inspired Arithmetic SFT")
    print("=" * 65)

    # --------------------------------------------------------
    # Initialize mixed-rank LoRA
    # --------------------------------------------------------

    model, tokenizer, bf16, trainable = create_model(
        architecture=args.architecture,
        dropout=args.dropout,
        seed=args.seed,
    )

    tokenizer.padding_side = "right"
    model.config.use_cache = False

    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 enabled: {bf16}")
    print(f"Architecture: {args.architecture}")

    print(f"Training prompt: direct")
    print(f"Validation prompt: {args.eval_prompt}")

    print(
        f"Validation token limit: "
        f"{args.eval_max_new_tokens}"
    )

    print(f"Trainable parameters: {trainable:,}")

    # --------------------------------------------------------
    # Prepare datasets
    # --------------------------------------------------------

    train_dataset = prepare_dataset(
        args,
        tokenizer,
    )

    validation_rows = read_rows(
        args.validation
    )

    if not validation_rows:
        raise ValueError(
            "Validation dataset is empty."
        )

    if not all("answer" in row for row in validation_rows):
        raise ValueError(
            "Validation dataset must contain answer labels."
        )

    print(f"\nValidation rows: {len(validation_rows):,}")

    collator = SFTDataCollator(tokenizer)

    validation_callback = ValidationCallback(
        args=args,
        tokenizer=tokenizer,
        validation_rows=validation_rows,
    )

    # --------------------------------------------------------
    # Training configuration
    # --------------------------------------------------------

    training_args = TrainingArguments(

        output_dir=str(args.output / "trainer"),

        num_train_epochs=args.epochs,

        max_steps=args.max_steps,

        per_device_train_batch_size=args.batch,

        gradient_accumulation_steps=args.grad_accum,

        learning_rate=args.lr,

        lr_scheduler_type="cosine",

        warmup_ratio=0.03,

        optim="adamw_torch",

        weight_decay=0.01,

        max_grad_norm=1.0,

        bf16=bf16,

        fp16=not bf16,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False,
        },

        logging_strategy="steps",

        logging_steps=10,

        # The custom validation callback saves
        # the best adapter automatically.

        save_strategy="no",

        eval_strategy="no",

        report_to="none",

        dataloader_num_workers=0,

        remove_unused_columns=False,

        seed=args.seed,

        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[validation_callback],
    )

    # --------------------------------------------------------
    # Save experiment configuration
    # --------------------------------------------------------

    config = {
        key: str(value)
        if isinstance(value, Path)
        else value
        for key, value in vars(args).items()
    }

    config.update({

        "method": "Difficulty-weighted SFT",

        "trainable_parameters": trainable,

        "rank_pattern": (
            LORA_CONFIGS[args.architecture]
        ),

        "training_prompt_mode": "direct",

        "validation_prompt_mode": args.eval_prompt,

        "validation_max_new_tokens": (
            args.eval_max_new_tokens
        ),

        "weighted_training_entries": len(train_dataset),

        "effective_batch_size": (
            args.batch * args.grad_accum
        ),

        "lr_scheduler": "cosine",

        "warmup_ratio": 0.03,
    })

    (args.output / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Start training
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("Starting V5a training")
    print("=" * 65)

    print(f"Maximum epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch}")

    print(
        f"Gradient accumulation: "
        f"{args.grad_accum}"
    )

    print(
        f"Effective batch size: "
        f"{args.batch * args.grad_accum}"
    )

    print(
        f"Difficulty weights: "
        f"{args.easy_weight}:"
        f"{args.medium_weight}:"
        f"{args.hard_weight}"
    )

    print(f"Early stopping patience: {args.patience}")

    torch.cuda.reset_peak_memory_stats()

    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    # --------------------------------------------------------
    # Save final adapter separately
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Save complete training history
    # --------------------------------------------------------

    (args.output / "history.json").write_text(
        json.dumps(
            trainer.state.log_history,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Save training statistics
    # --------------------------------------------------------

    stats = {

        "method": "Difficulty-weighted SFT",

        "architecture": args.architecture,

        "rank_pattern": (
            LORA_CONFIGS[args.architecture]
        ),

        "trainable_parameters": trainable,

        "weighted_training_entries": len(train_dataset),

        "requested_epochs": args.epochs,

        "completed_epochs": trainer.state.epoch,

        "optimizer_steps": trainer.state.global_step,

        "learning_rate": args.lr,

        "batch_size": args.batch,

        "gradient_accumulation": args.grad_accum,

        "effective_batch_size": (
            args.batch * args.grad_accum
        ),

        "difficulty_weights": {
            "easy": args.easy_weight,
            "medium": args.medium_weight,
            "hard": args.hard_weight,
        },

        "training_prompt_mode": "direct",

        "validation_prompt_mode": args.eval_prompt,

        "validation_max_new_tokens": (
            args.eval_max_new_tokens
        ),

        "best_accuracy": (
            validation_callback.best_accuracy
        ),

        "best_epoch": (
            validation_callback.best_epoch
        ),

        "best_step": (
            validation_callback.best_step
        ),

        "best_metrics": (
            validation_callback.best_metrics
        ),

        "seconds_including_validation": elapsed,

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

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("V5a training completed")
    print("=" * 65)

    print(json.dumps(stats, indent=2))

    print(
        f"\nBest validation accuracy: "
        f"{validation_callback.best_accuracy:.2%}"
    )

    print(
        f"Best epoch: "
        f"{validation_callback.best_epoch}"
    )

    if validation_callback.best_metrics:

        print("\nBest per-difficulty results:")

        print_metrics(
            validation_callback.best_metrics
        )

    print(
        f"\nBest adapter: "
        f"{args.output / 'best_adapter'}"
    )

    print(
        f"Final adapter: "
        f"{final_adapter}"
    )


if __name__ == "__main__":

    train(parse_args())
