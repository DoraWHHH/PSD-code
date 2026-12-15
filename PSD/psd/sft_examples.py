"""
Builders for SFT training samples used by the task-level and OPPU
training scripts.

Both scripts construct ``(prompt, full_prompt)`` pairs where

* ``prompt``      = task-template prompt (optionally with retrieved
                    history and / or a user profile prepended), and
* ``full_prompt`` = ``prompt`` ++ gold answer.

The two scripts differ only in the *source* of the records:

* :func:`build_task_lora_examples`   iterates over ``user_others``
  (for task-level training).
* :func:`build_oppu_lora_examples`   iterates over a single user's
  history records (for per-user training).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from utils import (
    extract_citation_title,
    extract_option,
    get_first_k_tokens,
)
from .prompting import get_extractor


# ----------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------
def _build_bm25_history(
    profile_records: List[Dict[str, Any]],
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
    truncate_tokens: int = 368,
) -> Tuple[BM25Okapi, List[str]]:
    """Build a BM25 index over a user's history records."""
    for record in profile_records:
        for key in record:
            record[key] = get_first_k_tokens(str(record[key]), truncate_tokens)

    history_list = [
        prompt_template[task_name]["retrieval_history"].format(**record)
        for record in profile_records
    ]
    tokenized_corpus = [doc.split(" ") for doc in history_list]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, history_list


def _format_prompt_pair_for_query(
    query_input: str,
    gold: str,
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
) -> Tuple[str, str]:
    """Return ``(prompt, full_prompt)`` for a non-citation task query."""
    extractor = get_extractor(task_name)
    article = get_first_k_tokens(extractor(query_input), 768)
    prompt = prompt_template[task_name]["prompt"].format(article)
    full_prompt = prompt_template[task_name]["full_prompt"].format(article, gold)
    return prompt, full_prompt


def _format_citation_prompt_pair(
    query_input: str,
    gold: str,
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
) -> Tuple[str, str]:
    """Return ``(prompt, full_prompt)`` for the citation task."""
    article = extract_citation_title(query_input)
    option1 = extract_option(query_input, 1)
    option2 = extract_option(query_input, 2)
    prompt = prompt_template[task_name]["prompt"].format(article, option1, option2)
    full_prompt = prompt_template[task_name]["full_prompt"].format(
        article, option1, option2, gold
    )
    return prompt, full_prompt


def _augment_with_history_and_profile(
    prompt: str,
    full_prompt: str,
    *,
    history_string: Optional[str],
    profile: Optional[str],
) -> Tuple[str, str]:
    """Prepend retrieved-history and / or profile blocks to a prompt pair."""
    if history_string:
        prompt = history_string + "\n" + prompt
        full_prompt = history_string + "\n" + full_prompt
    if profile:
        prompt = profile + "\n" + prompt
        full_prompt = profile + "\n" + full_prompt
    return prompt, full_prompt


# ----------------------------------------------------------------------
# Task-level LoRA: iterate over the "others" split, build SFT records.
# ----------------------------------------------------------------------
def build_task_lora_examples(
    train_users: List[Dict[str, Any]],
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
    *,
    k: int = 0,
    add_profile: bool = False,
    train_profile: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, str]]:
    """Materialise SFT examples for task-level LoRA training.

    Each input user contributes one example per query.  Retrieved
    history (BM25) and the optional user profile are prepended.
    """
    examples: List[Dict[str, str]] = []

    for i, user in enumerate(train_users):
        profile_text = None
        if add_profile and train_profile and i < len(train_profile):
            profile_text = train_profile[i]["output"]

        for q in user["query"]:
            if task_name == "citation":
                prompt, full_prompt = _format_citation_prompt_pair(
                    q["input"], q["gold"], task_name, prompt_template
                )
                article_for_query = extract_citation_title(q["input"])
            else:
                prompt, full_prompt = _format_prompt_pair_for_query(
                    q["input"], q["gold"], task_name, prompt_template
                )
                extractor = get_extractor(task_name)
                article_for_query = get_first_k_tokens(extractor(q["input"]), 768)

            history_string = None
            if k > 0 and len(user.get("profile", [])) > 0:
                bm25, history_list = _build_bm25_history(
                    user["profile"], task_name, prompt_template
                )
                tokenized_query = (
                    prompt_template[task_name]["retrieval_query_wokey"]
                    .format(article_for_query)
                    .split(" ")
                )
                retrieved = bm25.get_top_n(tokenized_query, history_list, n=k)
                history_string = "".join(retrieved)

            prompt, full_prompt = _augment_with_history_and_profile(
                prompt, full_prompt,
                history_string=history_string,
                profile=profile_text,
            )

            examples.append({"prompt": prompt, "full_prompt": full_prompt})

    return examples


# ----------------------------------------------------------------------
# OPPU per-user LoRA: iterate over one user's history records.
# ----------------------------------------------------------------------
def build_oppu_lora_examples(
    user_record: Dict[str, Any],
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
    *,
    k: int = 0,
    add_profile: bool = False,
    user_profile_text: Optional[str] = None,
    format_flag: bool = True,
) -> List[Dict[str, str]]:
    """Materialise SFT examples for one user's personal LoRA.

    Iterates over ``user_record['profile']``; for each historical entry
    builds an ``OPPU_input`` / ``OPPU_full`` pair using the task's
    OPPU prompt template, optionally augmented with BM25-retrieved
    earlier history and / or the user profile.
    """
    examples: List[Dict[str, str]] = []
    profile_records: List[Dict[str, Any]] = user_record.get("profile", [])

    for idx, record in enumerate(profile_records):
        # Truncate every field so the prompt stays inside the cutoff.
        for key in record:
            record[key] = get_first_k_tokens(str(record[key]), 768)

        prompt = prompt_template[task_name]["OPPU_input"].format(**record)
        full_prompt = prompt_template[task_name]["OPPU_full"].format(**record)

        history_string = None
        if k > 0 and idx > 0 and format_flag:
            visible_history = profile_records[:idx]
            bm25, history_list = _build_bm25_history(
                visible_history, task_name, prompt_template, truncate_tokens=768
            )
            tokenized_query = (
                prompt_template[task_name]["retrieval_query"]
                .format(**record)
                .split(" ")
            )
            retrieved = bm25.get_top_n(tokenized_query, history_list, n=k)
            history_string = "".join(retrieved)

        profile = user_profile_text if (add_profile and format_flag) else None

        prompt, full_prompt = _augment_with_history_and_profile(
            prompt, full_prompt,
            history_string=history_string,
            profile=profile,
        )

        examples.append({"prompt": prompt, "full_prompt": full_prompt})

    return examples
