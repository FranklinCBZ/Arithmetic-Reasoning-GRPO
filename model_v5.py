
import torch

from peft import LoraConfig, get_peft_model, PeftModel
from baseline import load_base, CAP


LORA_CONFIGS = {
    "mixed": {
        "q_proj": 4,
        "k_proj": 2,
        "v_proj": 4,
        "o_proj": 2,
        "gate_proj": 1,
        "up_proj": 1,
        "down_proj": 2,
    },

    "attention": {
        "q_proj": 7,
        "k_proj": 7,
        "v_proj": 7,
        "o_proj": 7,
    },

    "mlp": {
        "gate_proj": 2,
        "up_proj": 2,
        "down_proj": 2,
    },

    "qv": {
        "q_proj": 14,
        "v_proj": 14,
    },
}


def verify_parameters(model):

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Trainable parameters: {trainable:,}")
    print(f"Total parameters: {total:,}")
    print(f"Budget utilization: {trainable / CAP:.2%}")

    if not 0 < trainable <= CAP:
        raise ValueError(
            f"Parameter limit exceeded: {trainable:,}"
        )

    return trainable


def prepare_trainable_parameters(model):

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            if "lora_" not in name:
                raise RuntimeError(
                    f"Unexpected trainable parameter: {name}"
                )

            parameter.data = parameter.data.float()

    return verify_parameters(model)


def create_model(
    architecture="mixed",
    dropout=0.05,
    seed=42,
):

    from transformers import set_seed

    set_seed(seed)

    if architecture not in LORA_CONFIGS:
        raise ValueError(
            f"Unknown architecture: {architecture}"
        )

    model, tokenizer, bf16 = load_base()

    rank_pattern = LORA_CONFIGS[architecture].copy()

    alpha_pattern = {
        name: 2 * rank
        for name, rank in rank_pattern.items()
    }

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=1,
        lora_alpha=2,
        target_modules=list(rank_pattern.keys()),
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        lora_dropout=dropout,
        bias="none",
    )

    model = get_peft_model(model, config)

    print("=" * 60)
    print(f"LoRA architecture: {architecture}")
    print("=" * 60)

    for name, rank in rank_pattern.items():
        print(
            f"{name:12s} "
            f"rank={rank:2d}, "
            f"alpha={alpha_pattern[name]:2d}"
        )

    trainable = prepare_trainable_parameters(model)

    model.config.use_cache = False

    return model, tokenizer, bf16, trainable


def load_adapter(adapter_path, trainable=False):

    model, tokenizer, bf16 = load_base()

    if adapter_path is not None:
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=trainable,
        )

    if trainable:
        prepare_trainable_parameters(model)

    else:
        model.eval()

    return model, tokenizer, bf16


if __name__ == "__main__":

    model, tokenizer, bf16, trainable = create_model(
        architecture="mixed"
    )

    print("\nModel initialization successful.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 supported: {bf16}")

    assert trainable == 958464
