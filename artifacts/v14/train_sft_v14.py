
import argparse
import json
import random
import re
import sys

from pathlib import Path
from collections import Counter

import torch

from datasets import Dataset
from transformers import TrainerCallback

import train_sft_v12 as base

from reward_v5 import (
    messages,
    parse_answer,
)

from predict_v5 import (
    evaluate,
    read_rows,
    print_metrics,
    save_predictions,
)


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    extra = argparse.ArgumentParser(
        add_help=False
    )

    extra.add_argument(

        "--replay",

        type=Path,

        default=Path(
            "experiments/v14_replay/replay.jsonl"
        ),
    )

    extra.add_argument(

        "--supervision",

        choices=("replay", "structured"),

        default="replay",
    )

    extra.add_argument(

        "--structured-fraction",

        type=float,

        default=0.5,
    )

    extra.add_argument(

        "--weak-weight",

        type=int,

        default=3,
    )

    custom, remaining = extra.parse_known_args()

    old_argv = sys.argv

    try:

        sys.argv = [

            old_argv[0],

            *remaining,
        ]

        args = base.parse_args()

    finally:

        sys.argv = old_argv

    for name, value in vars(custom).items():

        setattr(args, name, value)

    if not 0 <= args.structured_fraction <= 1:

        raise ValueError(
            "Structured fraction must be between 0 and 1."
        )

    if args.weak_weight < 1:

        raise ValueError(
            "Weak-question weight must be positive."
        )

    return args


# ============================================================
# 2. Replay dataset
# ============================================================

def load_replay(path):

    with path.open(encoding="utf-8") as f:

        rows = [

            json.loads(line)

            for line in f

            if line.strip()
        ]

    result = {

        str(row["id"]): row

        for row in rows
    }

    if len(result) != len(rows):

        raise ValueError(
            "Duplicate replay IDs."
        )

    return result


def contains_two_digit_multiplication(expression):

    return bool(

        re.search(

            r"\b[1-9]\d\s*\*\s*[1-9]\d\b",

            expression,
        )
    )


# ============================================================
# 3. Selective supervision
# ============================================================

def prepare_dataset(args, tokenizer):

    rows = read_rows(args.data)

    replay = load_replay(args.replay)

    rng = random.Random(args.seed)

    if len(rows) != 1800:

        raise ValueError(
            "Expected 1800 official training questions."
        )

    train_ids = {

        str(row["id"])

        for row in rows
    }

    if len(train_ids) != len(rows):

        raise ValueError(
            "Duplicate training IDs."
        )

    if set(replay) != train_ids:

        raise ValueError(
            "Replay IDs do not match train.csv."
        )

    weights = {

        "easy": args.easy_weight,

        "medium": args.medium_weight,

        "hard": args.hard_weight,
    }

    samples = []

    saved_traces = []

    target_counts = Counter()

    weighted_target_counts = Counter()

    difficulty_counts = Counter()

    supervision_by_difficulty = {}

    lengths = []

    weak_questions = 0

    def encode_target(prompt, target):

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
                "Prompt prefix mismatch."
            )

        completion_length = (
            len(full_ids) - len(prompt_ids)
        )

        if (

            completion_length > 128

            or len(full_ids) > args.max_length
        ):

            return None

        sample = {

            "input_ids": full_ids,

            "attention_mask": (
                [1] * len(full_ids)
            ),

            "labels": (

                [-100] * len(prompt_ids)

                + full_ids[len(prompt_ids):]
            ),
        }

        return sample, completion_length

    for row in rows:

        row_id = str(row["id"])

        expression = row["expression"]

        answer = int(row["answer"])

        difficulty = row["difficulty"]

        previous = replay[row_id]

        # Verify source data against official train.csv.

        if (

            previous["expression"] != expression

            or int(previous["answer"]) != answer

            or previous["difficulty"] != difficulty
        ):

            raise ValueError(

                f"Replay source mismatch: {row_id}"
            )

        weak = not previous["greedy_correct"]

        if weak:
            weak_questions += 1

        prompt = messages(

            expression,

            mode="reasoning",
        )

        candidates = []

        # ----------------------------------------------------
        # Optional targeted structured supervision.
        # ----------------------------------------------------

        eligible = (

            args.supervision == "structured"

            and difficulty == "hard"

            and weak

            and contains_two_digit_multiplication(
                expression
            )
        )

        if (

            eligible

            and rng.random()
            < args.structured_fraction
        ):

            # Only imported for the optional structured mode.
            from arithmetic_trace_v13 import (
                build_trace,
                TRACE_STYLES,
            )

            for style in TRACE_STYLES:

                target = build_trace(

                    expression,

                    answer,

                    style=style,
                )

                candidates.append(

                    (
                        f"structured_{style}",
                        target,
                    )
                )

        # ----------------------------------------------------
        # Replay successful existing responses.
        # ----------------------------------------------------

        for response in previous[
            "correct_completions"
        ]:

            response = response.strip()

            if parse_answer(response) != answer:

                continue

            source = (

                "greedy_replay"

                if previous["greedy_correct"]

                else "sampled_replay"
            )

            candidates.append(

                (source, response)
            )

        # ----------------------------------------------------
        # Final-answer fallback.
        # ----------------------------------------------------

        candidates.append(

            (
                "answer_only",

                f"FINAL: {answer}",
            )
        )

        selected = None

        for target_type, target in candidates:

            if parse_answer(target) != answer:

                continue

            encoded = encode_target(

                prompt,

                target,
            )

            if encoded is None:

                continue

            sample, length = encoded

            selected = (

                target_type,

                target,

                sample,

                length,
            )

            break

        if selected is None:

            raise RuntimeError(

                f"No usable target: {row_id}"
            )

        (
            target_type,
            target,
            sample,
            length,
        ) = selected

        # Emphasize questions the original model failed.
        weight = weights[difficulty]

        if weak:

            weight *= args.weak_weight

        target_counts[target_type] += 1

        lengths.append(length)

        supervision_by_difficulty.setdefault(

            difficulty,

            Counter(),
        )

        supervision_by_difficulty[
            difficulty
        ][target_type] += 1

        for _ in range(weight):

            samples.append(sample.copy())

            weighted_target_counts[
                target_type
            ] += 1

            difficulty_counts[difficulty] += 1

        saved_traces.append({

            "id": row_id,

            "expression": expression,

            "answer": answer,

            "difficulty": difficulty,

            "initially_weak": weak,

            "target_type": target_type,

            "target": target,

            "completion_tokens": length,

            "weight": weight,
        })

    rng.shuffle(samples)

    with (

        args.output / "training_traces.jsonl"

    ).open(

        "w",

        encoding="utf-8",

    ) as f:

        for row in saved_traces:

            f.write(
                json.dumps(row) + "\n"
            )

    stats = {

        "supervision": args.supervision,

        "original_questions": len(rows),

        "weighted_entries": len(samples),

        "weak_questions": weak_questions,

        "target_counts": dict(target_counts),

        "weighted_target_counts": dict(
            weighted_target_counts
        ),

        "difficulty_counts": dict(
            difficulty_counts
        ),

        "supervision_by_difficulty": {

            key: dict(value)

            for key, value in
            supervision_by_difficulty.items()
        },

        "mean_target_tokens": (

            sum(lengths) / len(lengths)
        ),

        "max_target_tokens": max(lengths),

        "overlength_count": 0,

        "training_prompt": "reasoning",
    }

    base.save_json(

        args.output / "sampling_stats.json",

        stats,
    )

    print("\nV14 DATASET STATISTICS")

    print(json.dumps(stats, indent=2))

    return Dataset.from_list(samples)


# ============================================================
# 4. Original-reasoning validation only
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

        self.best_accuracy = -1.0

        self.best_step = None

        self.best_prompt = "reasoning"

        self.best_metrics = None

        self.best_by_prompt = {
            "reasoning": -1.0
        }

        self.best_trained_accuracy = -1.0

        self.best_trained_step = None

        # Compatibility with V12's reporting function.
        # These fields are removed from final V14 stats.
        self.best_trained_foil = None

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

        if self.last_step == step:

            return control

        self.last_step = step

        print("\n" + "=" * 65)

        print(f"V14 VALIDATION AT STEP {step}")

        print("=" * 65)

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

                prompt_mode="reasoning",

                max_new_tokens=128,
            )

        print_metrics(metrics)

        accuracy = metrics["all"]

        if accuracy > self.best_accuracy:

            self.best_accuracy = accuracy

            self.best_step = step

            self.best_metrics = metrics.copy()

            self.best_by_prompt[
                "reasoning"
            ] = accuracy

            self.no_improvement = 0

            base.save_adapter(

                model,

                self.tokenizer,

                self.args.output / "best_adapter",
            )

            save_predictions(

                self.args.output
                / "best_validation.csv",

                predictions,

                traces,

                metrics,
            )

            base.save_json(

                self.args.output
                / "best_metrics.json",

                {

                    "best_step": step,

                    "best_accuracy": accuracy,

                    "prompt_mode": "reasoning",

                    "metrics": metrics,
                },
            )

        else:

            self.no_improvement += 1

        # Preserve the strongest genuinely trained model.
        if (

            step > 0

            and accuracy > self.best_trained_accuracy
        ):

            self.best_trained_accuracy = accuracy

            self.best_trained_step = step

            base.save_adapter(

                model,

                self.tokenizer,

                self.args.output
                / "best_trained_adapter",
            )

            save_predictions(

                self.args.output
                / "best_trained_validation.csv",

                predictions,

                traces,

                metrics,
            )

            base.save_json(

                self.args.output
                / "best_trained_metrics.json",

                {

                    "step": step,

                    "accuracy": accuracy,

                    "metrics": metrics,
                },
            )

        self.history.append({

            "step": step,

            "epoch": float(state.epoch or 0),

            **metrics,
        })

        base.save_json(

            self.args.output
            / "validation_history.json",

            self.history,
        )

        if (

            self.args.patience > 0

            and self.no_improvement
            >= self.args.patience
        ):

            print("Early stopping triggered.")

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
# 5. Reuse V12 infrastructure
# ============================================================

def main():

    args = parse_args()

    original_prepare = base.prepare_dataset

    original_callback = base.ValidationCallback

    base.prepare_dataset = prepare_dataset

    base.ValidationCallback = ValidationCallback

    try:

        base.train(args)

    finally:

        base.prepare_dataset = original_prepare

        base.ValidationCallback = original_callback

    # Replace inherited V12-specific reporting metadata.
    for filename in ("config.json", "stats.json"):

        path = args.output / filename

        if not path.exists():

            continue

        data = json.loads(

            path.read_text(encoding="utf-8")
        )

        data["method"] = (
            "V14 selective supervision with replay"
        )

        data["supervision"] = args.supervision

        data["training_prompt"] = "reasoning"

        data["validation_prompts"] = [
            "reasoning"
        ]

        data["best_prompt"] = "reasoning"

        data.pop("best_trained_foil", None)

        data.pop("best_trained_foil_step", None)

        trained_path = (

            args.output
            / "best_trained_metrics.json"
        )

        if trained_path.exists():

            trained = json.loads(

                trained_path.read_text(
                    encoding="utf-8"
                )
            )

            data["best_trained_accuracy"] = (
                trained["accuracy"]
            )

            data["best_trained_step"] = (
                trained["step"]
            )

        base.save_json(path, data)


if __name__ == "__main__":

    main()
