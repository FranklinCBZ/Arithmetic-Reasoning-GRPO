
import argparse
import json
import math
import time

from collections import Counter
from pathlib import Path

import torch
from transformers import set_seed

from model_v5 import load_adapter
from predict_v5 import read_rows
from reward_v15 import (
    messages,
    parse_answer,
    INVALID,
)


# ============================================================
# Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Estimate training-question difficulty"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("train.csv"),
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("experiments/v4b_sft_grpo/adapter"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/v6_filter"),
    )

    parser.add_argument("--samples", type=int, default=8)

    # Number of distinct questions per generation batch.
    parser.add_argument("--batch", type=int, default=4)

    parser.add_argument("--temperature", type=float, default=1.0)

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
    )

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


# ============================================================
# Sampling weights
# ============================================================

def calculate_weight(
    correctness_rate,
    difficulty,
    reward_variance,
):

    p = correctness_rate

    # Highest at p=0.5, lowest at p=0 or p=1.
    informativeness = 4.0 * p * (1.0 - p)

    weight = 1.0 + 5.0 * informativeness

    # Preserve opportunities to learn correct formatting.
    if reward_variance > 0 and p == 0:
        weight = max(weight, 2.0)

    difficulty_multiplier = {
        "easy": 0.5,
        "medium": 1.0,
        "hard": 1.5,
    }

    weight *= difficulty_multiplier.get(
        difficulty, 1.0
    )

    return round(weight, 4)


# ============================================================
# Estimate question difficulty
# ============================================================

@torch.inference_mode()
def estimate_difficulty(args):

    if args.samples < 2:
        raise ValueError("At least two samples are required.")

    if args.batch < 1:
        raise ValueError("Batch size must be positive.")

    if args.temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if not 1 <= args.max_new_tokens <= 128:
        raise ValueError("Invalid completion limit.")

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output}"
        )

    set_seed(args.seed)

    rows = read_rows(args.data)

    if args.limit > 0:
        rows = rows[:args.limit]

    if not rows:
        raise ValueError("Training dataset is empty.")

    if not all(
        "answer" in row and "difficulty" in row
        for row in rows
    ):
        raise ValueError(
            "Expected labeled official training questions."
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("V6: Training Question Difficulty Estimation")
    print("=" * 65)

    model, tokenizer, _ = load_adapter(
        args.adapter,
        trainable=False,
    )

    model.eval()
    model.config.use_cache = True

    tokenizer.padding_side = "left"

    device = next(model.parameters()).device

    print(f"Training questions: {len(rows):,}")
    print(f"Samples per question: {args.samples}")
    print(f"Total completions: {len(rows) * args.samples:,}")
    print(f"Temperature: {args.temperature}")

    records = []

    start_time = time.monotonic()

    torch.cuda.reset_peak_memory_stats()

    output_file = args.output / "difficulty_scores.jsonl"

    with output_file.open("w", encoding="utf-8") as f:

        for start in range(0, len(rows), args.batch):

            batch = rows[start:start + args.batch]

            prompts = [
                tokenizer.apply_chat_template(
                    messages(
                        row["expression"],
                        mode="fewshot_foil",
                    ),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for row in batch
            ]

            inputs = tokenizer(
                prompts,
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(device)

            generated = model.generate(
                **inputs,

                max_new_tokens=args.max_new_tokens,

                do_sample=True,
                temperature=args.temperature,

                top_p=1.0,
                top_k=0,

                num_beams=1,

                num_return_sequences=args.samples,

                pad_token_id=tokenizer.pad_token_id,

                use_cache=True,
            )

            prompt_length = inputs["input_ids"].shape[1]

            completions = tokenizer.batch_decode(
                generated[:, prompt_length:],
                skip_special_tokens=True,
            )

            for i, row in enumerate(batch):

                target = int(row["answer"])

                group = completions[
                    i * args.samples:
                    (i + 1) * args.samples
                ]

                predictions = [
                    parse_answer(text)
                    for text in group
                ]

                valid_count = sum(
                    pred != INVALID
                    for pred in predictions
                )

                correct_count = sum(
                    pred == target
                    for pred in predictions
                )

                rewards = [
                    1.0 if pred == target
                    else 0.1 if pred != INVALID
                    else 0.0
                    for pred in predictions
                ]

                mean_reward = (
                    sum(rewards) / len(rewards)
                )

                reward_variance = sum(
                    (reward - mean_reward) ** 2
                    for reward in rewards
                ) / len(rewards)

                correctness_rate = (
                    correct_count / args.samples
                )

                valid_rate = (
                    valid_count / args.samples
                )

                if correct_count == 0:
                    category = "unsolved"

                elif correct_count == args.samples:
                    category = "solved"

                else:
                    category = "informative"

                weight = calculate_weight(
                    correctness_rate,
                    row["difficulty"],
                    reward_variance,
                )

                record = {
                    "id": row["id"],
                    "expression": row["expression"],
                    "difficulty": row["difficulty"],

                    "answer": target,

                    "samples": args.samples,

                    "correct_count": correct_count,
                    "valid_count": valid_count,

                    "correctness_rate": correctness_rate,
                    "valid_rate": valid_rate,

                    "mean_reward": mean_reward,

                    "reward_std": math.sqrt(
                        reward_variance
                    ),

                    "category": category,
                    "weight": weight,

                    "predictions": predictions,
                }

                records.append(record)

                f.write(
                    json.dumps(record) + "\n"
                )

            f.flush()

            processed = min(
                start + args.batch,
                len(rows),
            )

            if (
                processed % 100 == 0
                or processed == len(rows)
            ):

                print(
                    f"Processed: "
                    f"{processed}/{len(rows)}"
                )

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------

    categories = Counter(
        record["category"]
        for record in records
    )

    summary = {
        "adapter": str(args.adapter),
        "data": str(args.data),

        "questions": len(records),
        "samples_per_question": args.samples,

        "prompt_mode": "reasoning",
        "temperature": args.temperature,

        "max_new_tokens": args.max_new_tokens,

        "category_counts": dict(categories),

        "mean_correctness_rate": sum(
            r["correctness_rate"]
            for r in records
        ) / len(records),

        "mean_valid_rate": sum(
            r["valid_rate"]
            for r in records
        ) / len(records),

        "zero_reward_variance_rate": sum(
            r["reward_std"] < 1e-8
            for r in records
        ) / len(records),

        "by_difficulty": {},

        "seconds": time.monotonic() - start_time,

        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated()
            / 2**30
        ),

        "seed": args.seed,
    }

    for difficulty in ("easy", "medium", "hard"):

        subset = [
            r for r in records
            if r["difficulty"] == difficulty
        ]

        if not subset:
            continue

        summary["by_difficulty"][difficulty] = {
            "questions": len(subset),

            "mean_correctness_rate": sum(
                r["correctness_rate"]
                for r in subset
            ) / len(subset),

            "mean_valid_rate": sum(
                r["valid_rate"]
                for r in subset
            ) / len(subset),

            "mean_weight": sum(
                r["weight"]
                for r in subset
            ) / len(subset),

            "categories": dict(
                Counter(
                    r["category"]
                    for r in subset
                )
            ),
        }

    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("Difficulty estimation completed")
    print("=" * 65)

    print(json.dumps(summary, indent=2))

    print(f"\nDifficulty scores saved to: {output_file}")


if __name__ == "__main__":

    estimate_difficulty(parse_args())
