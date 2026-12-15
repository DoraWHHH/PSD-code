"""
Supervised fine-tuning tokenization helpers.

Both the task-level and per-user training scripts use the same
prompt-then-completion encoding scheme:

* ``full_prompt`` = ``prompt`` ++ gold answer
* labels for the prompt portion are masked to ``-100`` so only the
  answer contributes to the cross-entropy loss.

These helpers return *callables* that close over the tokenizer and
cutoff length so they can be used directly with ``Dataset.map``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict


IGNORE_INDEX = -100


def build_tokenize_fn(
    tokenizer,
    cutoff_len: int,
    add_eos_token: bool = False,
) -> Callable[[str, bool], Dict[str, Any]]:
    """Return a single-string tokenizer that optionally appends EOS.

    The returned function mirrors HuggingFace's behaviour but adds the
    EOS token only when (a) the encoded sequence still has room and
    (b) ``add_eos_token`` is True.
    """

    def _tokenize(prompt: str, append_eos: bool = add_eos_token) -> Dict[str, Any]:
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
            append_eos
            and len(result["input_ids"]) > 0
            and result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < cutoff_len
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()
        return result

    return _tokenize


def build_supervised_collate_map(
    tokenizer,
    cutoff_len: int,
    add_eos_token: bool = False,
) -> Callable[[Dict[str, str]], Dict[str, Any]]:
    """Return a ``Dataset.map``-compatible function for SFT examples.

    The input dict must contain ``prompt`` and ``full_prompt`` keys,
    where ``prompt`` is the prefix to be label-masked and
    ``full_prompt = prompt ++ gold``.

    Output keys are ``input_ids``, ``attention_mask`` and ``labels``,
    with the prompt portion of ``labels`` set to ``-100``.
    """
    tokenize = build_tokenize_fn(tokenizer, cutoff_len, add_eos_token=True)

    def _map(example: Dict[str, str]) -> Dict[str, Any]:
        full_prompt = example["full_prompt"]
        user_prompt = example["prompt"]

        tokenized_full = tokenize(full_prompt, append_eos=True)
        tokenized_prompt = tokenize(user_prompt, append_eos=add_eos_token)

        prompt_len = len(tokenized_prompt["input_ids"])
        if add_eos_token:
            prompt_len -= 1

        tokenized_full["labels"] = (
            [IGNORE_INDEX] * prompt_len + tokenized_full["labels"][prompt_len:]
        )
        return tokenized_full

    return _map
