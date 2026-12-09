
import argparse
import csv
import json
from pathlib import Path

import torch

from model_v5 import load_adapter
from reward_v15 import (
    messages,
    parse_answer,
    INVALID,
    PROMPT_MODES,
)


def read_rows(path):

    with open(
        path,
        newline="",
        encoding="utf-8-sig",
    ) as f:

        return list(csv.DictReader(f))


@torch.inference_mode()
def evaluate(
    model,
    tokenizer,
    rows,
    batch_size=16,
    prompt_mode="direct",
    max_new_tokens=128,
):

    if not 1 <= max_new_tokens <= 128:
        raise ValueError("Inference token limit exceeded.")

    was_training = model.training
    old_padding_side = tokenizer.padding_side
    old_cache = model.config.use_cache

    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"

    predictions = []
    traces = []

    device = next(model.parameters()).device

    try:

        for start in range(0, len(rows), batch_size):

            batch = rows[start:start + batch_size]

            prompts = [
                tokenizer.apply_chat_template(
                    messages(
                        row["expression"],
                        mode=prompt_mode,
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
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )

            prompt_length = inputs["input_ids"].shape[1]

            completions = tokenizer.batch_decode(
                generated[:, prompt_length:],
                skip_special_tokens=True,
            )

            for row, completion in zip(
                batch, completions
            ):

                prediction = parse_answer(completion)

                predictions.append({
                    "id": row["id"],
                    "answer": prediction,
                })

                trace = {
                    "id": row["id"],
                    "expression": row["expression"],
                    "completion": completion,
                    "prediction": prediction,
                    "valid": prediction != INVALID,
                }

                if "difficulty" in row:
                    trace["difficulty"] = row["difficulty"]

                if "answer" in row:

                    trace["target"] = int(row["answer"])

                    trace["correct"] = (
                        prediction == int(row["answer"])
                    )

                traces.append(trace)

    finally:

        model.config.use_cache = old_cache
        tokenizer.padding_side = old_padding_side
        model.train(was_training)

    n = len(traces)

    if n == 0:
        raise ValueError("Evaluation dataset is empty.")

    metrics = {
        "samples": n,

        "valid_rate": sum(
            t["valid"] for t in traces
        ) / n,

        # Proxy for visible working, not proof
        # of correct mathematical reasoning.
        "working_rate": sum(
            any(
                line.strip()
                and not line.strip().upper().startswith("FINAL:")
                for line in t["completion"].splitlines()
            )
            for t in traces
        ) / n,
    }

    if "answer" in rows[0]:

        for difficulty in (
            "all", "easy", "medium", "hard"
        ):

            subset = [
                t for t in traces
                if difficulty == "all"
                or t.get("difficulty") == difficulty
            ]

            if subset:

                metrics[difficulty] = sum(
                    t["correct"] for t in subset
                ) / len(subset)

    return metrics, predictions, traces


def print_metrics(metrics):

    print("\n" + "=" * 50)
    print("Evaluation results")
    print("=" * 50)

    for key in (
        "all",
        "easy",
        "medium",
        "hard",
        "valid_rate",
        "working_rate",
    ):

        if key in metrics:
            print(f"{key:15s}: {metrics[key]:.2%}")


def save_predictions(
    output,
    predictions,
    traces,
    metrics,
):

    output = Path(output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["id", "answer"],
        )

        writer.writeheader()
        writer.writerows(predictions)

    output.with_suffix(".jsonl").write_text(
        "".join(
            json.dumps(t) + "\n"
            for t in traces
        ),
        encoding="utf-8",
    )

    output.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved {len(predictions)} predictions to {output}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("validation.csv"),
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions.csv"),
    )

    parser.add_argument("--batch", type=int, default=16)

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--prompt",
        choices=PROMPT_MODES,
        default="fewshot_foil",
    )

    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()

    model, tokenizer, _ = load_adapter(
        args.adapter,
        trainable=False,
    )

    rows = read_rows(args.data)

    if args.limit > 0:
        rows = rows[:args.limit]

    metrics, predictions, traces = evaluate(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        batch_size=args.batch,
        prompt_mode=args.prompt,
        max_new_tokens=args.max_new_tokens,
    )

    print_metrics(metrics)

    save_predictions(
        args.output,
        predictions,
        traces,
        metrics,
    )


if __name__ == "__main__":
    main()
