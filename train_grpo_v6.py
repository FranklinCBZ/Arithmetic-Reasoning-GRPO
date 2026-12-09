
import argparse
import json
import random
import time

from collections import Counter
from pathlib import Path

import torch

from datasets import Dataset

from transformers import (
    TrainerCallback,
    set_seed,
)

from trl import (
    GRPOConfig,
    GRPOTrainer,
)

from model_v5 import (
    load_adapter,
    verify_parameters,
)

from reward_v5 import (
    messages,
    reward_v5,
)

from predict_v5 import (
    evaluate,
    read_rows,
    print_metrics,
    save_predictions,
)


# ============================================================
# 1. Configuration
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="V6 difficulty-filtered reasoning GRPO"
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
        "--adapter",
        type=Path,
        default=Path("experiments/v4b_sft_grpo/adapter"),
    )

    parser.add_argument(
        "--difficulty-scores",
        type=Path,
        default=Path(
            "experiments/v6_filter/difficulty_scores.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/v6_reasoning_grpo"),
    )

    # Optimization
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--lr", type=float, default=3e-5)

    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)

    parser.add_argument("--group-size", type=int, default=16)

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.0)

    parser.add_argument("--warmup-ratio", type=float, default=0.05)

    parser.add_argument(
        "--max-completion-length",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--max-prompt-length",
        type=int,
        default=256,
    )

    # Dataset configuration
    parser.add_argument(
        "--weighted-size",
        type=int,
        default=3600,
    )

    parser.add_argument(
        "--uniform-fraction",
        type=float,
        default=0.2,
    )

    # GRPO objective
    parser.add_argument(
        "--loss-type",
        choices=["grpo", "bnpo", "dr_grpo"],
        default="dr_grpo",
    )

    parser.add_argument(
        "--no-scale-rewards",
        action="store_true",
    )

    parser.add_argument(
        "--uniform",
        action="store_true",
    )

    # Validation
    parser.add_argument(
        "--eval-every",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--eval-batch",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--logging-steps",
        type=int,
        default=5,
    )

    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


# ============================================================
# 2. Validate arguments
# ============================================================

def validate_args(args):

    for path in (
        args.data,
        args.validation,
        args.adapter,
    ):

        if not path.exists():
            raise FileNotFoundError(path)

    if not args.uniform:

        if not args.difficulty_scores.exists():
            raise FileNotFoundError(
                args.difficulty_scores
            )

    if args.data.resolve() == args.validation.resolve():
        raise ValueError(
            "Training and validation must be separate."
        )

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output}"
        )

    if args.output.resolve() == args.adapter.resolve():
        raise ValueError(
            "Cannot overwrite the starting adapter."
        )

    if min(
        args.steps,
        args.batch,
        args.grad_accum,
        args.eval_every,
        args.eval_batch,
        args.weighted_size,
    ) < 1:
        raise ValueError("Invalid positive integer argument.")

    if args.group_size < 2:
        raise ValueError("Group size must be at least 2.")

    effective_batch = args.batch * args.grad_accum

    if effective_batch % args.group_size != 0:
        raise ValueError(
            "Effective batch must be divisible by group size."
        )

    if not 0 <= args.uniform_fraction <= 1:
        raise ValueError("Invalid uniform fraction.")

    if not 1 <= args.max_completion_length <= 128:
        raise ValueError("Invalid completion length.")

    if args.lr <= 0 or args.temperature <= 0 or args.beta < 0:
        raise ValueError("Invalid optimization argument.")


# ============================================================
# 3. Load difficulty scores
# ============================================================

def load_difficulty_scores(path):

    records = {}

    with open(path, encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            record = json.loads(line)

            row_id = str(record["id"])

            if row_id in records:
                raise ValueError(
                    f"Duplicate difficulty score: {row_id}"
                )

            records[row_id] = record

    return records


# ============================================================
# 4. Prepare weighted training dataset
# ============================================================

def prepare_dataset(args, tokenizer):

    rows = read_rows(args.data)

    if not rows:
        raise ValueError("Training dataset is empty.")

    original_counts = Counter(
        row["difficulty"]
        for row in rows
    )

    weights = []

    if args.uniform:

        weights = [1.0] * len(rows)

    else:

        scores = load_difficulty_scores(
            args.difficulty_scores
        )

        if len(scores) != len(rows):
            raise ValueError(
                "Difficulty scores must cover "
                "the complete training dataset."
            )

        for row in rows:

            row_id = str(row["id"])

            if row_id not in scores:
                raise ValueError(
                    f"Missing score for training ID {row_id}"
                )

            score = scores[row_id]

            # Check that scores belong to these exact
            # official training examples.

            if (
                score["expression"] != row["expression"]
                or int(score["answer"]) != int(row["answer"])
                or score["difficulty"] != row["difficulty"]
            ):
                raise ValueError(
                    f"Difficulty score mismatch: {row_id}"
                )

            weights.append(
                float(score["weight"])
            )

    # Normalize the difficulty-based sampling weights.
    weight_sum = sum(weights)

    if weight_sum <= 0:
        raise ValueError("Invalid difficulty weights.")

    # Mix weighted sampling with uniform exploration.
    sampling_probabilities = [
        (
            (1.0 - args.uniform_fraction)
            * weight / weight_sum
            + args.uniform_fraction / len(rows)
        )
        for weight in weights
    ]

    rng = random.Random(args.seed)

    # Preserve each original training question once,
    # then fill the remaining entries by weighted sampling.

    if args.weighted_size < len(rows):
        raise ValueError(
            "Weighted dataset must contain at least "
            "all original training rows."
        )

    sampled_rows = list(rows)

    extra_count = args.weighted_size - len(rows)

    sampled_rows.extend(
        rng.choices(
            rows,
            weights=sampling_probabilities,
            k=extra_count,
        )
    )

    rng.shuffle(sampled_rows)

    samples = []

    weighted_counts = Counter()

    max_prompt_tokens = 0

    for row in sampled_rows:

        prompt = messages(
            row["expression"],
            mode="reasoning",
        )

        prompt_ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
        )

        max_prompt_tokens = max(
            max_prompt_tokens,
            len(prompt_ids),
        )

        samples.append({
            "prompt": prompt,
            "answer": int(row["answer"]),
        })

        weighted_counts[row["difficulty"]] += 1

    if max_prompt_tokens > args.max_prompt_length:

        raise ValueError(
            f"Prompt requires {max_prompt_tokens} tokens, "
            f"but max_prompt_length is "
            f"{args.max_prompt_length}."
        )

    print("\nOriginal training distribution:")

    for key, count in original_counts.items():
        print(f"{key}: {count:,}")

    print("\nWeighted training distribution:")

    for key, count in weighted_counts.items():

        print(
            f"{key}: {count:,} "
            f"({count / len(samples):.2%})"
        )

    print(
        f"\nMaximum prompt tokens: "
        f"{max_prompt_tokens}"
    )

    print(
        f"Total training entries: "
        f"{len(samples):,}"
    )

    sampling_stats = {
        "original_counts": dict(original_counts),
        "weighted_counts": dict(weighted_counts),
        "original_questions": len(rows),
        "weighted_entries": len(samples),
        "uniform_fraction": args.uniform_fraction,
        "uniform_mode": args.uniform,
        "max_prompt_tokens": max_prompt_tokens,
    }

    (args.output / "sampling_stats.json").write_text(
        json.dumps(sampling_stats, indent=2),
        encoding="utf-8",
    )

    # Save the sampled IDs for reproducibility.

    (args.output / "sampled_training_ids.json").write_text(
        json.dumps(
            [row["id"] for row in sampled_rows],
            indent=2,
        ),
        encoding="utf-8",
    )

    return Dataset.from_list(samples)


# ============================================================
# 5. Greedy validation callback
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
        self.best_step = None
        self.best_metrics = None

        self.no_improvement = 0
        self.history = []

        self.last_evaluated_step = None

    def validate(self, model, state, control):

        step = state.global_step

        if self.last_evaluated_step == step:
            return control

        self.last_evaluated_step = step

        # Prevent validation from altering the training RNG
        # sequence or sampling behavior.

        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()]
        ):

            metrics, predictions, traces = evaluate(
                model=model,
                tokenizer=self.tokenizer,
                rows=self.validation_rows,
                batch_size=self.args.eval_batch,
                prompt_mode="reasoning",
                max_new_tokens=128,
            )

        print("\n" + "=" * 65)
        print(f"Validation at optimizer step {step}")
        print("=" * 65)

        print_metrics(metrics)

        accuracy = metrics["all"]

        self.history.append({
            "step": step,
            "epoch": float(state.epoch or 0),
            **metrics,
        })

        (self.args.output / "validation_history.json").write_text(
            json.dumps(self.history, indent=2),
            encoding="utf-8",
        )

        if accuracy > self.best_accuracy:

            self.best_accuracy = accuracy
            self.best_step = step
            self.best_metrics = metrics.copy()

            self.no_improvement = 0

            best_adapter = (
                self.args.output / "best_adapter"
            )

            best_adapter.mkdir(
                parents=True,
                exist_ok=True,
            )

            model.save_pretrained(
                str(best_adapter)
            )

            self.tokenizer.save_pretrained(
                str(best_adapter)
            )

            save_predictions(
                self.args.output / "best_validation.csv",
                predictions,
                traces,
                metrics,
            )

            best_stats = {
                "best_step": step,
                "best_accuracy": accuracy,
                "metrics": metrics,
                "prompt_mode": "reasoning",
                "max_new_tokens": 128,
            }

            (
                self.args.output
                / "best_metrics.json"
            ).write_text(
                json.dumps(best_stats, indent=2),
                encoding="utf-8",
            )

            print(
                f"\nNew best accuracy: "
                f"{accuracy:.2%}"
            )

            print(
                f"Best adapter saved to: "
                f"{best_adapter}"
            )

        else:

            self.no_improvement += 1

            print(
                f"\nNo improvement for "
                f"{self.no_improvement} evaluations."
            )

        if (
            self.args.patience > 0
            and self.no_improvement >= self.args.patience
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

        # Evaluate and preserve the original V4b model.
        # This guarantees that step 0 is a candidate for
        # best-checkpoint selection.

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
            and state.global_step % self.args.eval_every == 0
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
# 6. Main GRPO training
# ============================================================

def train(args):

    validate_args(args)

    set_seed(args.seed)

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("V6: Difficulty-Filtered Reasoning GRPO")
    print("=" * 65)

    # --------------------------------------------------------
    # Load V4b adapter
    # --------------------------------------------------------

    model, tokenizer, bf16 = load_adapter(
        args.adapter,
        trainable=True,
    )

    tokenizer.padding_side = "left"

    model.config.use_cache = False

    trainable = verify_parameters(model)

    print(
        f"Starting adapter: {args.adapter}"
    )

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    print(f"BF16 enabled: {bf16}")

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

    validation_callback = ValidationCallback(
        args=args,
        tokenizer=tokenizer,
        validation_rows=validation_rows,
    )

    # --------------------------------------------------------
    # GRPO configuration
    # --------------------------------------------------------

    config = GRPOConfig(

        output_dir=str(
            args.output / "trainer"
        ),

        max_steps=args.steps,

        per_device_train_batch_size=args.batch,

        gradient_accumulation_steps=args.grad_accum,

        num_generations=args.group_size,

        max_prompt_length=args.max_prompt_length,

        max_completion_length=args.max_completion_length,

        learning_rate=args.lr,

        lr_scheduler_type="cosine",

        warmup_ratio=args.warmup_ratio,

        optim="adamw_torch",

        weight_decay=0.0,

        max_grad_norm=1.0,

        temperature=args.temperature,

        top_p=1.0,

        top_k=None,

        beta=args.beta,

        loss_type=args.loss_type,

        scale_rewards=not args.no_scale_rewards,

        num_iterations=1,

        disable_dropout=True,

        bf16=bf16,

        fp16=not bf16,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        use_vllm=False,

        logging_steps=args.logging_steps,

        # Our custom callback saves the best checkpoint.

        save_strategy="no",

        eval_strategy="no",

        report_to="none",

        remove_unused_columns=False,

        dataloader_num_workers=0,

        seed=args.seed,

        data_seed=args.seed,
    )

    trainer = GRPOTrainer(
        model=model,

        args=config,

        processing_class=tokenizer,

        reward_funcs=reward_v5,

        train_dataset=train_dataset,

        callbacks=[validation_callback],
    )

    # --------------------------------------------------------
    # Save reproducibility configuration
    # --------------------------------------------------------

    experiment_config = {
        key: str(value)
        if isinstance(value, Path)
        else value
        for key, value in vars(args).items()
    }

    experiment_config.update({
        "trainable_parameters": trainable,
        "training_prompt_mode": "reasoning",
        "validation_prompt_mode": "reasoning",
        "inference_max_new_tokens": 128,
        "reward_function": "original arithmetic reward",
        "scale_rewards": not args.no_scale_rewards,
        "disable_dropout": True,
    })

    (args.output / "config.json").write_text(
        json.dumps(
            experiment_config,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nTraining configuration:")

    print(f"Optimizer steps: {args.steps}")

    print(f"Learning rate: {args.lr}")

    print(f"Generation group size: {args.group_size}")

    print(f"KL penalty: {args.beta}")

    print(f"Loss type: {args.loss_type}")

    print(
        f"Scale rewards: "
        f"{not args.no_scale_rewards}"
    )

    print(
        f"Effective batch size: "
        f"{args.batch * args.grad_accum}"
    )

    print(
        f"Validation interval: "
        f"{args.eval_every}"
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    torch.cuda.reset_peak_memory_stats()

    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    # --------------------------------------------------------
    # Save final adapter separately
    # --------------------------------------------------------

    final_adapter = args.output / "final_adapter"

    trainer.save_model(
        str(final_adapter)
    )

    tokenizer.save_pretrained(
        str(final_adapter)
    )

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history = trainer.state.log_history

    (args.output / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    def average_metric(key):

        values = [
            float(entry[key])
            for entry in history
            if key in entry
        ]

        if not values:
            return None

        return sum(values) / len(values)

    stats = {
        "method": "Reasoning-oriented filtered GRPO",

        "initial_adapter": str(args.adapter),

        "trainable_parameters": trainable,

        "requested_steps": args.steps,

        "completed_steps": trainer.state.global_step,

        "learning_rate": args.lr,

        "group_size": args.group_size,

        "temperature": args.temperature,

        "beta": args.beta,

        "loss_type": args.loss_type,

        "scale_rewards": not args.no_scale_rewards,

        "weighted_training_entries": len(train_dataset),

        "mean_reward": average_metric("reward"),

        "mean_zero_reward_std_fraction": (
            average_metric("frac_reward_zero_std")
        ),

        "mean_completion_length": (
            average_metric("completions/mean_length")
        ),

        "best_accuracy": (
            validation_callback.best_accuracy
        ),

        "best_step": (
            validation_callback.best_step
        ),

        "best_metrics": (
            validation_callback.best_metrics
        ),

        "initial_metrics": (
            validation_callback.history[0]
        ),

        "seconds_including_validation": elapsed,

        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated()
            / 2**30
        ),

        "gpu": torch.cuda.get_device_name(0),

        "seed": args.seed,
    }

    (args.output / "stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("V6 training completed")
    print("=" * 65)

    print(json.dumps(stats, indent=2))

    print(
        f"\nBest validation accuracy: "
        f"{validation_callback.best_accuracy:.2%}"
    )

    print(
        f"Best optimizer step: "
        f"{validation_callback.best_step}"
    )

    print(
        f"Best adapter: "
        f"{args.output / 'best_adapter'}"
    )


if __name__ == "__main__":

    train(parse_args())
