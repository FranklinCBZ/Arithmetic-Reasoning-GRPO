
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
        description="V7 category-balanced reasoning GRPO"
    )

    # Dataset and adapter paths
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
        default=Path(
            "experiments/v6_reasoning_grpo/best_adapter"
        ),
    )

    parser.add_argument(
        "--difficulty-scores",
        type=Path,
        default=Path(
            "experiments/v7_filter/difficulty_scores.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/v7_refinement"
        ),
    )

    # Optimization
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-5)

    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)

    parser.add_argument("--group-size", type=int, default=16)

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.0)

    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05,
    )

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

    # Category-balanced dataset
    parser.add_argument(
        "--weighted-size",
        type=int,
        default=3600,
    )

    parser.add_argument(
        "--solved-fraction",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--informative-fraction",
        type=float,
        default=0.65,
    )

    parser.add_argument(
        "--unsolved-fraction",
        type=float,
        default=0.15,
    )

    # Additional preference for difficult questions
    parser.add_argument(
        "--easy-weight",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--medium-weight",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--hard-weight",
        type=float,
        default=2.0,
    )

    # Retained for compatibility with V6
    parser.add_argument(
        "--uniform-fraction",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--uniform",
        action="store_true",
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

    # Validation
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--eval-batch",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=4,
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

    rng = random.Random(args.seed)

    original_counts = Counter(
        row["difficulty"] for row in rows
    )

    # --------------------------------------------------------
    # Validate sampling configuration
    # --------------------------------------------------------

    fractions = {
        "solved": args.solved_fraction,
        "informative": args.informative_fraction,
        "unsolved": args.unsolved_fraction,
    }

    if any(
        value < 0 or value > 1
        for value in fractions.values()
    ):
        raise ValueError(
            "Sampling fractions must be between 0 and 1."
        )

    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError(
            "Sampling fractions must sum to 1.0."
        )

    difficulty_weights = {
        "easy": args.easy_weight,
        "medium": args.medium_weight,
        "hard": args.hard_weight,
    }

    if any(
        value <= 0
        for value in difficulty_weights.values()
    ):
        raise ValueError(
            "Difficulty weights must be positive."
        )

    # --------------------------------------------------------
    # Load refreshed difficulty scores
    # --------------------------------------------------------

    category_pools = {
        "solved": [],
        "informative": [],
        "unsolved": [],
    }

    score_lookup = {}

    if not args.uniform:

        score_lookup = load_difficulty_scores(
            args.difficulty_scores
        )

        if len(score_lookup) != len(rows):
            raise ValueError(
                "Difficulty scores must cover "
                "the complete training dataset."
            )

        for row in rows:

            row_id = str(row["id"])

            if row_id not in score_lookup:
                raise ValueError(
                    f"Missing difficulty score: {row_id}"
                )

            score = score_lookup[row_id]

            # Verify these are the exact original
            # training questions and labels.

            if (
                score["expression"] != row["expression"]
                or int(score["answer"]) != int(row["answer"])
                or score["difficulty"] != row["difficulty"]
            ):
                raise ValueError(
                    f"Difficulty score mismatch: {row_id}"
                )

            category = score["category"]

            if category not in category_pools:
                raise ValueError(
                    f"Unknown category: {category}"
                )

            category_pools[category].append(row)

    # --------------------------------------------------------
    # Display category distribution
    # --------------------------------------------------------

    print("\nOriginal training distribution:")

    for difficulty in ("easy", "medium", "hard"):

        print(
            f"{difficulty:12s}: "
            f"{original_counts[difficulty]:,}"
        )

    if not args.uniform:

        print("\nDifficulty estimation categories:")

        for category, pool in category_pools.items():

            print(
                f"{category:12s}: "
                f"{len(pool):,} "
                f"({len(pool) / len(rows):.2%})"
            )

    # --------------------------------------------------------
    # Construct the category-balanced dataset
    # --------------------------------------------------------

    sampled_rows = []
    sampled_categories = Counter()

    if args.uniform:

        sampled_rows = rng.choices(
            rows,
            k=args.weighted_size,
        )

        sampled_categories["uniform"] = len(
            sampled_rows
        )

    else:

        target_counts = {
            "solved": int(
                args.weighted_size
                * args.solved_fraction
            ),

            "informative": int(
                args.weighted_size
                * args.informative_fraction
            ),
        }

        target_counts["unsolved"] = (
            args.weighted_size
            - target_counts["solved"]
            - target_counts["informative"]
        )

        for category, target_count in target_counts.items():

            pool = category_pools[category]

            if target_count == 0:
                continue

            if not pool:
                raise ValueError(
                    f"No questions available for {category}"
                )

            weights = []

            for row in pool:

                score = score_lookup[str(row["id"])]

                difficulty = row["difficulty"]

                base_weight = difficulty_weights[
                    difficulty
                ]

                p = float(
                    score["correctness_rate"]
                )

                # --------------------------------------------
                # Informative questions:
                # Prefer questions producing mixed answers.
                # Maximum informativeness occurs at p=0.5.
                # --------------------------------------------

                if category == "informative":

                    informativeness = (
                        4.0 * p * (1.0 - p)
                    )

                    base_weight *= (
                        1.0 + 3.0 * informativeness
                    )

                # --------------------------------------------
                # Unsolved questions:
                # Preserve exploration of difficult problems.
                # --------------------------------------------

                elif category == "unsolved":

                    if score["reward_std"] > 1e-8:

                        base_weight *= 1.5

                weights.append(base_weight)

            # Ensure coverage of every informative and
            # unsolved question when the allocation permits.
            # Fill remaining entries by weighted sampling.

            if (
                category in ("informative", "unsolved")
                and target_count >= len(pool)
            ):

                selected = list(pool)

                selected.extend(
                    rng.choices(
                        pool,
                        weights=weights,
                        k=target_count - len(pool),
                    )
                )

            else:

                selected = rng.choices(
                    pool,
                    weights=weights,
                    k=target_count,
                )

            sampled_rows.extend(selected)

            sampled_categories[category] += len(
                selected
            )

    rng.shuffle(sampled_rows)

    # --------------------------------------------------------
    # Convert to conversational GRPO dataset
    # --------------------------------------------------------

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
            f"Maximum prompt length is "
            f"{max_prompt_tokens}, exceeding "
            f"{args.max_prompt_length}."
        )

    # --------------------------------------------------------
    # Display sampled dataset statistics
    # --------------------------------------------------------

    print("\nV7 sampled category distribution:")

    for category, count in sampled_categories.items():

        print(
            f"{category:12s}: "
            f"{count:,} "
            f"({count / len(samples):.2%})"
        )

    print("\nV7 sampled difficulty distribution:")

    for difficulty in ("easy", "medium", "hard"):

        count = weighted_counts[difficulty]

        print(
            f"{difficulty:12s}: "
            f"{count:,} "
            f"({count / len(samples):.2%})"
        )

    unique_questions = len({
        str(row["id"])
        for row in sampled_rows
    })

    print(
        f"\nUnique training questions: "
        f"{unique_questions:,}"
    )

    print(
        f"Total training entries: "
        f"{len(samples):,}"
    )

    print(
        f"Maximum prompt tokens: "
        f"{max_prompt_tokens}"
    )

    # --------------------------------------------------------
    # Save sampling statistics
    # --------------------------------------------------------

    sampling_stats = {
        "sampling_method": (
            "uniform"
            if args.uniform
            else "category_balanced"
        ),

        "original_counts": dict(
            original_counts
        ),

        "original_category_counts": {
            category: len(pool)
            for category, pool
            in category_pools.items()
        },

        "sampled_category_counts": dict(
            sampled_categories
        ),

        "weighted_counts": dict(
            weighted_counts
        ),

        "category_fractions": fractions,

        "difficulty_weights": difficulty_weights,

        "original_questions": len(rows),

        "unique_sampled_questions": unique_questions,

        "weighted_entries": len(samples),

        "max_prompt_tokens": max_prompt_tokens,

        "uniform_mode": args.uniform,
    }

    (
        args.output / "sampling_stats.json"
    ).write_text(
        json.dumps(sampling_stats, indent=2),
        encoding="utf-8",
    )

    (
        args.output / "sampled_training_ids.json"
    ).write_text(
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
    print("V7: Category-Balanced Reasoning GRPO")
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
        "method": "Category-balanced reasoning GRPO",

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
    print("V7 training completed")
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
