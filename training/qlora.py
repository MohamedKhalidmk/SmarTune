"""
training/qlora.py

The automatic QLoRA decision, kept apart from finetune.py so it can run
without torch, for example in the hosted demo of the dashboard.
"""

from __future__ import annotations

import re


# ============================================================
# Configuration
# ============================================================

BYTES_PER_PARAM = {
    "fp32": 4,
    "bf16": 2,
    "int4": 0.5,  # 4-bit quantization (QLoRA)
}

LORA_OVERHEAD_FACTOR = 1.3


# ============================================================
# Model-size estimation
# ============================================================

def _estimate_param_count_billions(model_name: str) -> float:
    """
    Estimate model size in billions of parameters.

    First tries to parse the parameter count directly from the model
    name, e.g. "Qwen2.5-1.5B-Instruct" -> 1.5 or "Llama-3-8B" -> 8.

    If the model name does not contain a parseable size, falls back to
    loading only the model configuration and estimating parameter count
    from its architecture dimensions.
    """

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*[bB](?:illion)?",
        model_name,
    )

    if match:
        return float(match.group(1))

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_name)

    hidden_size = getattr(config, "hidden_size", None)
    num_layers = getattr(config, "num_hidden_layers", None)
    vocab_size = getattr(config, "vocab_size", None)

    if not all([hidden_size, num_layers, vocab_size]):
        raise ValueError(
            f"Could not parse a size from model name {model_name!r} "
            "and its config doesn't expose the fields needed to "
            "estimate one. Pass the size explicitly if you hit this."
        )

    approx_params = (
        12 * num_layers * hidden_size**2
        + 2 * vocab_size * hidden_size
    )

    return approx_params / 1e9


# ============================================================
# QLoRA decision
# ============================================================

def decide_qlora(
    model_name: str,
    num_gpus: int,
    gpu_memory_gb: float,
    safety_margin: float = 0.8,
) -> tuple[bool, str]:
    """
    Decide whether QLoRA is needed instead of standard LoRA.

    Returns:
        (should_use_qlora, reason)
    """

    params_billion = _estimate_param_count_billions(model_name)

    bf16_size_gb = (
        params_billion
        * BYTES_PER_PARAM["bf16"]
        * LORA_OVERHEAD_FACTOR
    )

    int4_size_gb = (
        params_billion
        * BYTES_PER_PARAM["int4"]
        * LORA_OVERHEAD_FACTOR
    )

    available_gb = (
        num_gpus
        * gpu_memory_gb
        * safety_margin
    )

    if bf16_size_gb <= available_gb:
        return False, (
            f"~{params_billion:.1f}B parameter model fits comfortably "
            f"in bf16 (~{bf16_size_gb:.1f}GB estimated) within your "
            f"{available_gb:.1f}GB available across {num_gpus} GPU(s). "
            "Using standard LoRA."
        )

    if int4_size_gb <= available_gb:
        return True, (
            f"~{params_billion:.1f}B parameter model does not fit in "
            f"bf16 (~{bf16_size_gb:.1f}GB estimated) within your "
            f"{available_gb:.1f}GB available, but does fit 4-bit "
            f"quantized (~{int4_size_gb:.1f}GB). Switching to QLoRA."
        )

    return True, (
        f"~{params_billion:.1f}B parameter model does not comfortably "
        f"fit even 4-bit quantized (~{int4_size_gb:.1f}GB estimated) "
        f"within your {available_gb:.1f}GB available. Recommending "
        "QLoRA anyway as the best available option, but this run may "
        "still hit an out-of-memory error — consider a smaller model "
        "or more/larger GPUs."
    )
