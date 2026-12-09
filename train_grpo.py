
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer

from baseline import load_base, CAP
from reward import messages, arithmetic_reward


# ============================================================
# Configuration
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="GRPO training with SFT warm start"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("train.csv")
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("experiments/v4a_sft/adapter")
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/v4b_sft_grpo")
    )

    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--lr", type=float, default=2e-5)

    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=16)

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.005)

    parser.add_argument("--max-prompt-length", type=int, default=128)
    parser.add_argument("--max-completion-length", type=int, default=128)

    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=5)

    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


# ============================================================
# Validate configuration
# ============================================================

def validate_args(args):

    if not args.adapter.exists():
        raise FileNotFoundError(
            f"SFT adapter not found: {args.adapter}"
        )

    if not args.data.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {args.data}"
        )

    if args.output.resolve() == args.adapter.resolve():
        raise ValueError(
            "Output directory must not overwrite input adapter."
        )

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output}"
        )

    if min(args.batch, args.grad_accum, args.steps) < 1:
        raise ValueError("Batch, accumulation and steps must be positive.")

    effective_batch = args.batch * args.grad_accum

    if args.group_size < 2:
        raise ValueError(
            "GRPO requires at least two generations per prompt."
        )

    if effective_batch % args.group_size != 0:
        raise ValueError(
            "Effective batch size must be divisible "
            "by the generation group size."
        )

    if args.temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if args.beta < 0:
        raise ValueError("Beta cannot be negative.")

    print(f"Effective batch size: {effective_batch}")

    print(
        f"Prompt groups per optimizer step: "
        f"{effective_batch // args.group_size}"
    )


# ============================================================
# Prepare dataset
# ============================================================

def prepare_dataset(data_path):

    with open(
        data_path,
        newline="",
        encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    samples = []

    for row in rows:

        samples.append({
            "prompt": messages(row["expression"]),
            "answer": int(row["answer"]),
        })

    dataset = Dataset.from_list(samples)

    print(f"Training samples: {len(dataset):,}")

    print("\nExample training sample:")
    print(dataset[0])

    return dataset


# ============================================================
# GRPO training
# ============================================================

def train(args):

    validate_args(args)
    set_seed(args.seed)

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("V4b: SFT Warm Start + Optimized GRPO")
    print("=" * 65)

    # --------------------------------------------------------
    # Load frozen base model
    # --------------------------------------------------------

    model, tokenizer, bf16 = load_base()

    tokenizer.padding_side = "left"

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 enabled: {bf16}")

    # --------------------------------------------------------
    # Load existing SFT adapter
    # --------------------------------------------------------

    print(f"Loading SFT adapter: {args.adapter}")

    model = PeftModel.from_pretrained(
        model,
        str(args.adapter),
        is_trainable=True
    )

    model.config.use_cache = False

    # Keep trainable adapters in FP32.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(f"Total parameters: {total_parameters:,}")

    print(
        f"Parameter budget utilization: "
        f"{100 * trainable_parameters / CAP:.2f}%"
    )

    assert 0 < trainable_parameters <= CAP, (
        "Trainable parameter limit exceeded."
    )

    adapter_config = model.peft_config["default"]

    print(f"LoRA rank: {adapter_config.r}")
    print(f"LoRA alpha: {adapter_config.lora_alpha}")
    print(f"LoRA dropout: {adapter_config.lora_dropout}")
    print(f"Target modules: {adapter_config.target_modules}")

    # --------------------------------------------------------
    # Prepare training dataset
    # --------------------------------------------------------

    train_dataset = prepare_dataset(args.data)

    # --------------------------------------------------------
    # GRPO configuration
    # --------------------------------------------------------

    config = GRPOConfig(

        output_dir=str(args.output / "checkpoints"),

        max_steps=args.steps,

        # Batch configuration
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.group_size,

        # Sequence lengths
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,

        # Optimization
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,

        optim="adamw_torch",
        weight_decay=0.0,
        max_grad_norm=1.0,

        # Generation
        temperature=args.temperature,
        top_p=1.0,
        top_k=None,

        # GRPO objective
        beta=args.beta,
        loss_type="grpo",
        num_iterations=1,

        # Disable dropout for consistent policy/reference
        # log-probability calculations.
        disable_dropout=True,

        # GPU precision
        bf16=bf16,
        fp16=not bf16,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        # Use standard Transformers generation.
        use_vllm=False,

        # Logging
        logging_strategy="steps",
        logging_steps=args.logging_steps,

        # Checkpointing
        save_strategy="steps",
        save_steps=args.save_steps,
        save_safetensors=True,

        # Runtime configuration
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,

        seed=args.seed,
        data_seed=args.seed,
    )

    # --------------------------------------------------------
    # Initialize GRPOTrainer
    # --------------------------------------------------------

    trainer = GRPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        reward_funcs=arithmetic_reward,
        train_dataset=train_dataset,
    )

    # --------------------------------------------------------
    # Save experiment configuration
    # --------------------------------------------------------

    experiment_config = {
        key: str(value)
        if isinstance(value, Path)
        else value
        for key, value in vars(args).items()
    }

    experiment_config.update({
        "method": "SFT + GRPO",
        "lora_rank": adapter_config.r,
        "lora_alpha": adapter_config.lora_alpha,
        "lora_dropout": adapter_config.lora_dropout,
        "target_modules": sorted(
            adapter_config.target_modules
        ),
        "trainable_parameters": trainable_parameters,
        "reward_function": "original arithmetic_reward",
        "lr_scheduler": "cosine",
        "loss_type": "grpo",
        "disable_dropout": True,
    })

    (args.output / "config.json").write_text(
        json.dumps(experiment_config, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Start training
    # --------------------------------------------------------

    print("\nStarting GRPO training...")
    print(f"Optimizer steps: {args.steps}")
    print(f"Group size: {args.group_size}")
    print(f"Microbatch size: {args.batch}")
    print(f"Gradient accumulation: {args.grad_accum}")
    print(f"Learning rate: {args.lr}")
    print(f"Temperature: {args.temperature}")
    print(f"KL penalty: {args.beta}")
    print(f"Completion length: {args.max_completion_length}")

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()

    trainer.train()

    elapsed = time.monotonic() - start

    # --------------------------------------------------------
    # Save final adapter
    # --------------------------------------------------------

    adapter_path = args.output / "adapter"

    trainer.save_model(str(adapter_path))

    tokenizer.save_pretrained(
        str(adapter_path)
    )

    # --------------------------------------------------------
    # Save complete training history
    # --------------------------------------------------------

    history = trainer.state.log_history

    (args.output / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Summarize GRPO metrics
    # --------------------------------------------------------

    reward_values = [
        entry["reward"]
        for entry in history
        if "reward" in entry
    ]

    zero_std_values = [
        entry["frac_reward_zero_std"]
        for entry in history
        if "frac_reward_zero_std" in entry
    ]

    completion_lengths = [
        entry["completions/mean_length"]
        for entry in history
        if "completions/mean_length" in entry
    ]

    kl_values = [
        entry["kl"]
        for entry in history
        if "kl" in entry
    ]

    def average(values):
        return (
            sum(values) / len(values)
            if values else None
        )

    stats = {
        "method": "SFT + GRPO",

        "initial_adapter": str(args.adapter),

        "trainable_parameters": trainable_parameters,

        "lora_rank": adapter_config.r,
        "lora_alpha": adapter_config.lora_alpha,

        "training_samples": len(train_dataset),

        "steps": args.steps,
        "learning_rate": args.lr,

        "batch_size": args.batch,
        "gradient_accumulation": args.grad_accum,

        "effective_batch_size": (
            args.batch * args.grad_accum
        ),

        "group_size": args.group_size,
        "temperature": args.temperature,
        "beta": args.beta,

        "max_completion_length": (
            args.max_completion_length
        ),

        "mean_reward": average(reward_values),

        "final_reward": (
            reward_values[-1]
            if reward_values else None
        ),

        "mean_zero_reward_std_fraction": (
            average(zero_std_values)
        ),

        "mean_completion_length": (
            average(completion_lengths)
        ),

        "mean_kl": average(kl_values),

        "seconds": elapsed,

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

    print("\n" + "=" * 65)
    print("GRPO training completed")
    print("=" * 65)

    print(json.dumps(stats, indent=2))

    print(f"\nFinal adapter saved to: {adapter_path}")


if __name__ == "__main__":

    args = parse_args()

    train(args)
