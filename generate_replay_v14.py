
import argparse
import json
import random

from pathlib import Path
from collections import Counter

import torch

from transformers import set_seed

from model_v5 import load_adapter

from reward_v5 import (
    messages,
    parse_answer,
    INVALID,
)

from predict_v5 import read_rows


def parse_args():

    parser = argparse.ArgumentParser(
        description="Generate verified V14 training replay"
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path(
            "experiments/v12a_foil_sft/best_adapter"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/v14_replay"),
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    rows,
    samples,
    temperature,
    greedy=False,
):

    prompts = [

        tokenizer.apply_chat_template(

            messages(
                row["expression"],
                mode="reasoning",
            ),

            tokenize=False,

            add_generation_prompt=True,
        )

        for row in rows
    ]

    inputs = tokenizer(

        prompts,

        padding=True,

        add_special_tokens=False,

        return_tensors="pt",

    ).to(model.device)

    kwargs = {

        "max_new_tokens": 128,

        "pad_token_id": tokenizer.pad_token_id,

        "num_beams": 1,

        "do_sample": not greedy,

        "num_return_sequences": samples,

        "use_cache": True,
    }

    if greedy:

        kwargs.update({

            "temperature": None,

            "top_p": None,

            "top_k": None,
        })

    else:

        kwargs.update({

            "temperature": temperature,

            "top_p": 1.0,

            "top_k": 0,
        })

    outputs = model.generate(
        **inputs,
        **kwargs,
    )

    prompt_length = inputs["input_ids"].shape[1]

    generated = outputs[:, prompt_length:]

    texts = tokenizer.batch_decode(

        generated,

        skip_special_tokens=True,
    )

    return [

        texts[i * samples:(i + 1) * samples]

        for i in range(len(rows))
    ]


def main():

    args = parse_args()

    if args.samples < 1 or args.batch < 1:

        raise ValueError(
            "Samples and batch must be positive."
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

    random.seed(args.seed)

    # Only official training questions are used.
    rows = read_rows(Path("train.csv"))

    if len(rows) != 1800:

        raise ValueError(
            "Expected 1800 training questions."
        )

    model, tokenizer, bf16 = load_adapter(

        args.adapter,

        trainable=False,
    )

    model.eval()

    model.config.use_cache = True

    tokenizer.padding_side = "left"

    records = []

    # ========================================================
    # Stage 1: Greedy replay generation
    # ========================================================

    print("\nGenerating greedy training responses...")

    for start in range(0, len(rows), args.batch):

        batch = rows[start:start + args.batch]

        completions = generate(

            model,

            tokenizer,

            batch,

            samples=1,

            temperature=None,

            greedy=True,
        )

        for row, candidates in zip(
            batch,
            completions,
        ):

            answer = int(row["answer"])

            text = candidates[0].strip()

            prediction = parse_answer(text)

            correct = prediction == answer

            records.append({

                "id": str(row["id"]),

                "expression": row["expression"],

                "difficulty": row["difficulty"],

                "answer": answer,

                "greedy_completion": text,

                "greedy_prediction": prediction,

                "greedy_correct": correct,

                "correct_completions": (
                    [text] if correct else []
                ),

                "sampled_count": 0,

                "sampled_correct_count": 0,
            })

        if (
            start % (args.batch * 20) == 0
            or start + args.batch >= len(rows)
        ):

            print(
                f"Greedy: "
                f"{min(start + args.batch, len(rows))}"
                f"/{len(rows)}"
            )

    # ========================================================
    # Stage 2: Sample only failed training questions
    # ========================================================

    failed = [

        row for row in records

        if not row["greedy_correct"]
    ]

    print(
        f"\nGreedy failures: "
        f"{len(failed)}/{len(records)}"
    )

    print("\nSampling alternative correct responses...")

    for start in range(0, len(failed), args.batch):

        batch = failed[start:start + args.batch]

        completions = generate(

            model,

            tokenizer,

            batch,

            samples=args.samples,

            temperature=args.temperature,

            greedy=False,
        )

        for row, candidates in zip(
            batch,
            completions,
        ):

            correct = [

                text.strip()

                for text in candidates

                if parse_answer(text) == row["answer"]
            ]

            row["sampled_count"] = len(candidates)

            row["sampled_correct_count"] = len(correct)

            # Deduplicate identical responses.
            row["correct_completions"] = list(
                dict.fromkeys(correct)
            )

        print(
            f"Resampling: "
            f"{min(start + args.batch, len(failed))}"
            f"/{len(failed)}"
        )

    # ========================================================
    # Stage 3: Save verified training responses
    # ========================================================

    output_path = args.output / "replay.jsonl"

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for row in records:

            f.write(
                json.dumps(row) + "\n"
            )

    summary = {

        "source_adapter": str(args.adapter),

        "source_dataset": "train.csv",

        "training_questions": len(records),

        "greedy_correct": sum(

            row["greedy_correct"]

            for row in records
        ),

        "greedy_accuracy": (

            sum(
                row["greedy_correct"]
                for row in records
            )

            / len(records)
        ),

        "replay_available": sum(

            bool(row["correct_completions"])

            for row in records
        ),

        "unresolved_questions": sum(

            not row["correct_completions"]

            for row in records
        ),

        "difficulty": {},
    }

    for difficulty in (
        "easy",
        "medium",
        "hard",
    ):

        subset = [

            row for row in records

            if row["difficulty"] == difficulty
        ]

        summary["difficulty"][difficulty] = {

            "questions": len(subset),

            "greedy_correct": sum(

                row["greedy_correct"]

                for row in subset
            ),

            "replay_available": sum(

                bool(row["correct_completions"])

                for row in subset
            ),

            "unresolved": sum(

                not row["correct_completions"]

                for row in subset
            ),
        }

    (
        args.output / "summary.json"
    ).write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8",
    )

    print("\nReplay generation completed.")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":

    main()
