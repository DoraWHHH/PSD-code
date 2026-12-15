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
DEFAULT_TARGET_MODULES: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"]


@dataclass
class DefaultLoraConfig:
    """Hyperparameters of the per-user / per-task LoRA adapter."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: List[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))


DEFAULT_LORA_CONFIG = DefaultLoraConfig()


@dataclass
class DefaultTrainingArgs:
    """Hyperparameters of the SFT loop used by both training scripts."""

    output_dir: str = "outputs/"
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    optim: str = "adamw_torch"
    num_train_epochs: int = 3
    save_strategy: str = "no"
    logging_steps: int = 50
    learning_rate: float = 2e-4
    weight_decay: float = 1e-2
    bf16: bool = True
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    group_by_length: bool = True
    lr_scheduler_type: str = "cosine"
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
    arguments; everything else can be specified through ``extra``.
    Gradient-checkpointing kwargs are populated automatically when
    ``num_train_epochs > 0``.
    """
    cfg = asdict(DEFAULT_TRAINING_ARGS)
    if not torch.cuda.is_available():
        cfg["use_cpu"] = True
        cfg["bf16"] = False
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
    base_model.config.use_cache = False
    base_model.requires_grad_(False)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return base_model


def cast_norm_layers_to_float32(model) -> None:
    """Replicate the original code's ``norm`` -> fp32 cast for stability."""
    for name, module in model.named_modules():
        if "norm" in name:
            module = module.to(torch.float32)
