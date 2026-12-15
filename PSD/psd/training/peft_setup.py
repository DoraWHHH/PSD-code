"""
LoRA / training-arguments factories shared by the task-level and
per-user (OPPU) training scripts.

Centralising the configuration here means the two training entry points
remain in lock-step: changing the LoRA rank or learning rate touches a
single file rather than a copy in every script.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import torch
import transformers
from peft import LoraConfig, prepare_model_for_kbit_training


# ----------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------
DEFAULT_TARGET_MODULES: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]


@dataclass
class DefaultLoraConfig:
    """Hyperparameters of the per-user / per-task LoRA adapter."""

    r: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: List[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))


DEFAULT_LORA_CONFIG = DefaultLoraConfig()


@dataclass
class DefaultTrainingArgs:
    """Hyperparameters of the SFT loop used by both training scripts."""

    output_dir: str = "outputs/"
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 1
    optim: str = "adamw_torch"
    num_train_epochs: int = 3
    save_steps: int = int(1e9)        # effectively disable intermediate saves
    logging_steps: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    bf16: bool = True
    max_grad_norm: float = 0.3
    warmup_ratio: float = 0.1
    group_by_length: bool = True
    lr_scheduler_type: str = "linear"
    report_to: str = "none"


DEFAULT_TRAINING_ARGS = DefaultTrainingArgs()


# ----------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------
def build_lora_config(
    overrides: Optional[Dict[str, Any]] = None,
) -> LoraConfig:
    """Construct a HuggingFace ``LoraConfig`` from the package defaults."""
    cfg = asdict(DEFAULT_LORA_CONFIG)
    if overrides:
        cfg.update(overrides)
    return LoraConfig(**cfg)


def build_training_arguments(
    *,
    per_device_train_batch_size: Optional[int] = None,
    num_train_epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> transformers.TrainingArguments:
    """Construct a ``TrainingArguments`` with project-wide defaults.

    The most frequently overridden knobs are exposed as keyword
    arguments; everything else can be patched through ``extra``.
    Gradient-checkpointing kwargs are populated automatically when
    ``num_train_epochs > 0``.
    """
    cfg = asdict(DEFAULT_TRAINING_ARGS)
    if per_device_train_batch_size is not None:
        cfg["per_device_train_batch_size"] = per_device_train_batch_size
    if num_train_epochs is not None:
        cfg["num_train_epochs"] = num_train_epochs
    if learning_rate is not None:
        cfg["learning_rate"] = learning_rate
    if extra:
        cfg.update(extra)

    if cfg["num_train_epochs"] > 0:
        cfg["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return transformers.TrainingArguments(**cfg)


def prepare_base_model_for_training(base_model):
    """Apply gradient checkpointing and ``prepare_model_for_kbit_training``.

    Both training scripts apply this preamble; pulling it into one place
    avoids configuration drift.
    """
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model = prepare_model_for_kbit_training(base_model)
    return base_model


def cast_norm_layers_to_float32(model) -> None:
    """Replicate the original code's ``norm`` -> fp32 cast for stability."""
    for name, module in model.named_modules():
        if "norm" in name:
            module = module.to(torch.float32)
