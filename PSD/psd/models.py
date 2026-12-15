"""
Model and tokenizer loading utilities.

These helpers centralise the boilerplate around special-token
configuration, LoRA merging, and the optional MLP-classifier load so
the inference script stays declarative.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .classifier import MLPClassifier


def load_tokenizer(model_name: str):
    """Load a tokenizer and ensure all special tokens are populated."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, padding_side="left", trust_remote_code=True
    )

    if tokenizer.bos_token is None:
        tokenizer.bos_token = (
            "<|im_start|>" if "<|im_start|>" in tokenizer.get_vocab() else "<s>"
        )
    if tokenizer.eos_token is None:
        tokenizer.eos_token = (
            "<|im_end|>" if "<|im_end|>" in tokenizer.get_vocab() else "</s>"
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = (
            "<|pad|>" if "<|pad|>" in tokenizer.get_vocab() else tokenizer.eos_token
        )

    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
    tokenizer.eos_token_id = tokenizer.convert_tokens_to_ids(tokenizer.eos_token)
    tokenizer.bos_token_id = tokenizer.convert_tokens_to_ids(tokenizer.bos_token)
    return tokenizer


def load_base_model(model_name: str, device: str, tokenizer):
    """Load the base causal-LM with bf16 weights and aligned special tokens."""
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    base_model.config.use_cache = True
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.config.eos_token_id = tokenizer.eos_token_id
    return base_model


def merge_task_lora(base_model, task_lora_path: str, verbose: bool = True):
    """Load a task-level LoRA adapter into ``base_model`` and merge it.

    If the path does not exist or merging fails, the input model is
    returned unchanged (with a printed warning).
    """
    if not os.path.exists(task_lora_path):
        if verbose:
            print(f"   [warn] Task LoRA not found at {task_lora_path}")
        return base_model

    try:
        model_with_task_lora = PeftModel.from_pretrained(
            base_model, task_lora_path, is_trainable=False
        )
        merged = model_with_task_lora.merge_and_unload()
        if verbose:
            print("   [ok]   Task LoRA merged")
        return merged
    except Exception as e:
        if verbose:
            print(f"   [warn] Failed to merge task LoRA: {e}")
        return base_model


def load_target_model(target_model_path: str, tokenizer):
    """Load the verifier ("target") model used by speculative decoding."""
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    target_model.config.use_cache = True
    target_model.config.pad_token_id = tokenizer.pad_token_id
    target_model.config.eos_token_id = tokenizer.eos_token_id
    target_model.eval()
    return target_model


def load_mlp_classifier(
    classifier_path: str,
    input_dim: int,
    device: str,
    hidden_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> MLPClassifier:
    """Instantiate ``MLPClassifier`` and load weights from disk."""
    classifier = MLPClassifier(input_dim=input_dim, hidden_dim=hidden_dim)
    classifier.load_state_dict(torch.load(classifier_path, map_location=device))
    classifier.to(device)
    classifier = classifier.to(dtype)
    classifier.eval()
    return classifier


def load_user_lora(base_model, user_lora_path: str):
    """Wrap ``base_model`` with a user-specific LoRA adapter (read-only)."""
    user_model = PeftModel.from_pretrained(
        base_model, user_lora_path, is_trainable=False
    )
    user_model.eval()
    return user_model


def get_target_model_dims(target_model) -> Tuple[int, int]:
    """Return ``(hidden_size, num_layers)`` of a HuggingFace decoder LM."""
    hidden_dim = target_model.config.hidden_size
    if hasattr(target_model.model, "layers"):
        num_layers = len(target_model.model.layers)
    else:
        num_layers = getattr(target_model.config, "num_hidden_layers", 48)
    return hidden_dim, num_layers
