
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

from reward_v8 import (
    messages,
    reward_v8,
)

from predict_v8 import (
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
        description="V9 mixed-prompt arithmetic-focused GRPO"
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
        "--adapter",
        type=Path,
        default=Path(
            "experiments/v7_refinement/best_adapter"
        ),
    )

    parser.add_argument(
        "--difficulty-scores",
        type=Path,
        default=Path(
            "experiments/v9_filter_reasoning/"
            "difficulty_scores.jsonl"
        ),
    )

    parser.add_argument(
        "--decomposition-scores",
        type=Path,
        default=Path(
            "experiments/v9_filter_decompose/"
            "difficulty_scores.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/v9_mixed_grpo"
        ),
    )

    # Optimization

    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=2e-5)

    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)

    parser.add_argument("--group-size", type=int, default=16)

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )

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

    # Mixed-prompt dataset

    parser.add_argument(
        "--weighted-size",
        type=int,
        default=3600,
    )

    parser.add_argument(
        "--decompose-fraction",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--multiplication-weight",
        type=float,
        default=3.0,
    )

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
        default=5,
    )

    parser.add_argument(
        "--logging-steps",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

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

    if not args.uniform:

        if not args.decomposition_scores.exists():

            raise FileNotFoundError(
                args.decomposition_scores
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

    import re
    import math

    rows = read_rows(args.data)

    if not rows:

        raise ValueError(
            "Training dataset is empty."
        )

    if not 0 <= args.decompose_fraction <= 1:

        raise ValueError(
            "Invalid decomposition fraction."
        )

    if args.multiplication_weight <= 0:

        raise ValueError(
            "Multiplication weight must be positive."
        )

    if args.weighted_size < len(rows):

        raise ValueError(
            "Weighted size must retain all "
            "original training questions."
        )

    rng = random.Random(args.seed)

    original_counts = Counter(
        row["difficulty"] for row in rows
    )

    prompt_modes = (
        "reasoning",
        "decompose_minimal",
    )

    # ========================================================
    # Load prompt-specific difficulty scores
    # ========================================================

    score_tables = {}

    if not args.uniform:

        score_tables["reasoning"] = (
            load_difficulty_scores(
                args.difficulty_scores
            )
        )

        score_tables["decompose_minimal"] = (
            load_difficulty_scores(
                args.decomposition_scores
            )
        )

        for mode, scores in score_tables.items():

            if len(scores) != len(rows):

                raise ValueError(
                    f"Incomplete difficulty scores: {mode}"
                )

            for row in rows:

                row_id = str(row["id"])

                if row_id not in scores:

                    raise ValueError(
                        f"Missing difficulty score: "
                        f"{mode}, {row_id}"
                    )

                score = scores[row_id]

                if (
                    score["expression"] != row["expression"]
                    or int(score["answer"]) != int(row["answer"])
                    or score["difficulty"] != row["difficulty"]
                ):

                    raise ValueError(
                        f"Difficulty score mismatch: "
                        f"{mode}, {row_id}"
                    )

    # ========================================================
    # Identify two-digit multiplication
    # ========================================================

    def has_two_digit_multiplication(expression):

        return bool(
            re.search(
                r"\b[1-9][0-9]\s*\*\s*[1-9][0-9]\b",
                expression,
            )
        )

    # ========================================================
    # Calculate sampling weights
    # ========================================================

    def calculate_weight(row, mode):

        if args.uniform:

            return 1.0

        score = score_tables[mode][
            str(row["id"])
        ]

        p = float(
            score["correctness_rate"]
        )

        # Reward variance preference

        informativeness = (
            4.0 * p * (1.0 - p)
        )

        weight = (
            1.0 + 5.0 * informativeness
        )

        # Preserve exploration of unsolved questions.

        if p == 0:

            weight = max(weight, 2.0)

        # Give additional preference to difficult arithmetic.

        difficulty_multiplier = {
            "easy": 0.5,
            "medium": 1.0,
            "hard": 1.5,
        }

        weight *= difficulty_multiplier.get(
            row["difficulty"],
            1.0,
        )

        # Focus additional samples on two-digit multiplication.

        if has_two_digit_multiplication(
            row["expression"]
        ):

            weight *= args.multiplication_weight

        if not math.isfinite(weight) or weight <= 0:

            raise ValueError(
                "Invalid sampling weight."
            )

        return weight

    # ========================================================
    # Preserve all original training questions
    # ========================================================

    shuffled_rows = list(rows)

    rng.shuffle(shuffled_rows)

    original_decompose_count = round(
        len(rows) * args.decompose_fraction
    )

    sampled_pairs = []

    for i, row in enumerate(shuffled_rows):

        if i < original_decompose_count:

            mode = "decompose_minimal"

        else:

            mode = "reasoning"

        sampled_pairs.append(
            (row, mode)
        )

    # ========================================================
    # Allocate additional samples
    # ========================================================

    total_decompose_count = round(
        args.weighted_size
        * args.decompose_fraction
    )

    total_reasoning_count = (
        args.weighted_size
        - total_decompose_count
    )

    existing_counts = Counter(
        mode for _, mode in sampled_pairs
    )

    additional_counts = {
        "reasoning": (
            total_reasoning_count
            - existing_counts["reasoning"]
        ),

        "decompose_minimal": (
            total_decompose_count
            - existing_counts["decompose_minimal"]
        ),
    }

    for mode in prompt_modes:

        extra_count = additional_counts[mode]

        if extra_count <= 0:

            continue

        weights = [
            calculate_weight(row, mode)
            for row in rows
        ]

        weight_sum = sum(weights)

        # Mix focused sampling with uniform exploration.

        probabilities = [
            (
                (1.0 - args.uniform_fraction)
                * weight / weight_sum

                + args.uniform_fraction
                / len(rows)
            )
            for weight in weights
        ]

        selected_rows = rng.choices(
            rows,
            weights=probabilities,
            k=extra_count,
        )

        sampled_pairs.extend(
            (row, mode)
            for row in selected_rows
        )

    rng.shuffle(sampled_pairs)

    # ========================================================
    # Build conversational GRPO dataset
    # ========================================================

    samples = []

    weighted_counts = Counter()
    prompt_counts = Counter()
    structure_counts = Counter()

    prompt_difficulty_counts = {
        mode: Counter()
        for mode in prompt_modes
    }

    max_prompt_tokens = 0

    for row, mode in sampled_pairs:

        prompt = messages(
            row["expression"],
            mode=mode,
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

        weighted_counts[
            row["difficulty"]
        ] += 1

        prompt_counts[mode] += 1

        prompt_difficulty_counts[mode][
            row["difficulty"]
        ] += 1

        if has_two_digit_multiplication(
            row["expression"]
        ):

            structure_counts[
                "two_digit_multiplication"
            ] += 1

        else:

            structure_counts["other"] += 1

    if len(samples) != args.weighted_size:

        raise RuntimeError(
            "Unexpected weighted dataset size."
        )

    if max_prompt_tokens > args.max_prompt_length:

        raise ValueError(
            f"Prompt length {max_prompt_tokens} "
            f"exceeds {args.max_prompt_length}."
        )

    unique_questions = len({
        str(row["id"])
        for row, _ in sampled_pairs
    })

    if unique_questions != len(rows):

        raise RuntimeError(
            "Original training question coverage lost."
        )

    # ========================================================
    # Display sampling statistics
    # ========================================================

    print("\nOriginal training distribution:")

    for difficulty, count in original_counts.items():

        print(
            f"{difficulty}: {count:,}"
        )

    print("\nV9 weighted training distribution:")

    for difficulty, count in weighted_counts.items():

        print(
            f"{difficulty}: "
            f"{count:,} "
            f"({count / len(samples):.2%})"
        )

    print("\nV9 prompt distribution:")

    for mode, count in prompt_counts.items():

        print(
            f"{mode}: "
            f"{count:,} "
            f"({count / len(samples):.2%})"
        )

    print("\nArithmetic structure distribution:")

    for structure, count in structure_counts.items():

        print(
            f"{structure}: "
            f"{count:,} "
            f"({count / len(samples):.2%})"
        )

    print(
        f"\nUnique questions: "
        f"{unique_questions:,}"
    )

    print(
        f"Weighted entries: "
        f"{len(samples):,}"
    )

    print(
        f"Maximum prompt tokens: "
        f"{max_prompt_tokens}"
    )

    # ========================================================
    # Save reproducibility information
    # ========================================================

    sampling_stats = {

        "sampling_method": (
            "mixed_prompt_arithmetic_weighted"
        ),

        "original_questions": len(rows),

        "unique_sampled_questions": unique_questions,

        "weighted_entries": len(samples),

        "original_counts": dict(
            original_counts
        ),

        "weighted_counts": dict(
            weighted_counts
        ),

        "prompt_counts": dict(
            prompt_counts
        ),

        "prompt_difficulty_counts": {
            mode: dict(counts)
            for mode, counts
            in prompt_difficulty_counts.items()
        },

        "structure_counts": dict(
            structure_counts
        ),

        "multiplication_weight": (
            args.multiplication_weight
        ),

        "decompose_fraction": (
            args.decompose_fraction
        ),

        "uniform_fraction": (
            args.uniform_fraction
        ),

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
            [
                {
                    "id": row["id"],
                    "prompt_mode": mode,
                }
                for row, mode in sampled_pairs
            ],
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

        self.prompt_modes = (
            "reasoning",
            "decompose_minimal",
        )

        self.best_accuracy = -1.0
        self.best_step = None
        self.best_metrics = None
        self.best_prompt = None

        self.best_by_prompt = {
            mode: -1.0
            for mode in self.prompt_modes
        }

        self.no_improvement = 0
        self.history = []

        self.last_evaluated_step = None

    def save_adapter(self, model, path):

        path.mkdir(
            parents=True,
            exist_ok=True,
        )

        model.save_pretrained(
            str(path)
        )

        self.tokenizer.save_pretrained(
            str(path)
        )

    def validate(self, model, state, control):

        step = state.global_step

        if self.last_evaluated_step == step:

            return control

        self.last_evaluated_step = step

        print("\n" + "=" * 65)

        print(
            f"V9 validation at optimizer step {step}"
        )

        print("=" * 65)

        improved = False

        results = {}

        for mode in self.prompt_modes:

            print(f"\nPrompt: {mode}")

            with torch.random.fork_rng(
                devices=[
                    torch.cuda.current_device()
                ]
            ):

                metrics, predictions, traces = evaluate(
                    model=model,
                    tokenizer=self.tokenizer,
                    rows=self.validation_rows,
                    batch_size=self.args.eval_batch,
                    prompt_mode=mode,
                    max_new_tokens=128,
                )

            print_metrics(metrics)

            results[mode] = metrics.copy()

            accuracy = metrics["all"]

            # ------------------------------------------------
            # Preserve best checkpoint for each prompt.
            # ------------------------------------------------

            if accuracy > self.best_by_prompt[mode]:

                self.best_by_prompt[mode] = accuracy

                adapter_path = (
                    self.args.output
                    / f"best_adapter_{mode}"
                )

                self.save_adapter(
                    model,
                    adapter_path,
                )

                save_predictions(
                    self.args.output
                    / f"best_validation_{mode}.csv",

                    predictions,
                    traces,
                    metrics,
                )

            # ------------------------------------------------
            # Preserve best global adapter and fixed prompt.
            # ------------------------------------------------

            if accuracy > self.best_accuracy:

                self.best_accuracy = accuracy
                self.best_step = step
                self.best_metrics = metrics.copy()
                self.best_prompt = mode

                improved = True

                self.save_adapter(
                    model,
                    self.args.output / "best_adapter",
                )

                save_predictions(
                    self.args.output
                    / "best_validation.csv",

                    predictions,
                    traces,
                    metrics,
                )

                best_stats = {

                    "best_step": step,

                    "best_accuracy": accuracy,

                    "prompt_mode": mode,

                    "max_new_tokens": 128,

                    "metrics": metrics,
                }

                (
                    self.args.output
                    / "best_metrics.json"
                ).write_text(
                    json.dumps(
                        best_stats,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                print(
                    f"\nNew global best: "
                    f"{accuracy:.2%}"
                )

                print(
                    f"Best prompt: {mode}"
                )

        # ====================================================
        # Log both prompt results
        # ====================================================

        self.history.append({

            "step": step,

            "epoch": float(
                state.epoch or 0
            ),

            "reasoning": results["reasoning"],

            "decompose_minimal": (
                results["decompose_minimal"]
            ),

            "best_accuracy_so_far": (
                self.best_accuracy
            ),

            "best_prompt_so_far": (
                self.best_prompt
            ),
        })

        (
            self.args.output
            / "validation_history.json"
        ).write_text(
            json.dumps(
                self.history,
                indent=2,
            ),
            encoding="utf-8",
        )

        # ====================================================
        # Early stopping
        # ====================================================

        if improved:

            self.no_improvement = 0

        else:

            self.no_improvement += 1

            print(
                f"\nNo global improvement for "
                f"{self.no_improvement} evaluations."
            )

        print("\nCurrent best results:")

        for mode, accuracy in self.best_by_prompt.items():

            print(
                f"{mode}: "
                f"{accuracy:.2%}"
            )

        print(
            f"Global best: "
            f"{self.best_accuracy:.2%}"
        )

        print(
            f"Global best prompt: "
            f"{self.best_prompt}"
        )

        if (
            self.args.patience > 0
            and self.no_improvement
            >= self.args.patience
        ):

            print(
                "\nEarly stopping triggered."
            )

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
    print("V9: Mixed-Prompt Arithmetic-Focused GRPO")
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

        reward_funcs=reward_v8,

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
        "training_prompt_mode": "mixed",

        "training_prompt_modes": [
            "reasoning",
            "decompose_minimal",
        ],

        "validation_prompt_modes": [
            "reasoning",
            "decompose_minimal",
        ],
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
        "best_prompt": validation_callback.best_prompt,

        "best_by_prompt": validation_callback.best_by_prompt,

        "method": "Mixed-prompt arithmetic-focused GRPO",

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
    print("V9 training completed")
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
