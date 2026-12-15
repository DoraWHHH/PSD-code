"""
Prompt construction helpers.

This module wires the per-task article extractors from :mod:`utils` into
a single ``EXTRACTORS`` dict and provides :func:`build_prompt`, which
assembles the final input string fed to the model.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from utils import (
    extract_citation_title,
    extract_movie,
    extract_news_cat,
    extract_news_headline,
    extract_product_review,
    extract_scholarly_title,
    extract_tweet_paraphrasing,
    get_first_k_tokens,
)


# Map task name -> article-extractor function.
EXTRACTORS: Dict[str, Callable[[str], str]] = {
    "citation": extract_citation_title,
    "movie_tagging": extract_movie,
    "news_categorize": extract_news_cat,
    "news_headline": extract_news_headline,
    "product_rating": extract_product_review,
    "scholarly_title": extract_scholarly_title,
    "tweet_paraphrase": extract_tweet_paraphrasing,
}


def get_extractor(task_name: str) -> Callable[[str], str]:
    """Return the article extractor for ``task_name`` or identity if unknown."""
    return EXTRACTORS.get(task_name, lambda x: x)


def build_prompt(
    query_input: str,
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
    k: int = 0,
    user_profile: Optional[str] = None,
    bm25_model=None,
    history_list_data: Optional[List[str]] = None,
    add_profile: bool = False,
) -> str:
    """Assemble the full prompt for a single query.

    The structure is:

        [optional retrieved history]
        [optional user profile]
        [task-specific prompt templated with the test article]

    Parameters
    ----------
    query_input : str
        The raw input string from the dataset.
    task_name : str
        One of the keys in :data:`EXTRACTORS`.
    prompt_template : dict
        Loaded ``prompt.json`` mapping.
    k : int
        Number of BM25-retrieved history items to prepend (0 disables retrieval).
    user_profile : str or None
        Pre-computed user profile text; only prepended when
        ``add_profile`` is True.
    bm25_model : rank_bm25.BM25Okapi or None
        Pre-built BM25 index over ``history_list_data``.
    history_list_data : list[str] or None
        Pre-formatted history strings indexed by ``bm25_model``.
    add_profile : bool
    """
    extractor = get_extractor(task_name)
    test_article = extractor(query_input)
    test_prompt = prompt_template[task_name]["prompt"].format(test_article)

    if k > 0 and bm25_model is not None and history_list_data is not None:
        try:
            tokenized_query = (
                prompt_template[task_name]["retrieval_query_wokey"]
                .format(test_article)
                .split(" ")
            )
            retrieved_history = bm25_model.get_top_n(
                tokenized_query, history_list_data, n=k
            )
            test_prompt = "".join(retrieved_history) + "\n" + test_prompt
        except Exception:
            # Retrieval is best-effort; fall back to no-history prompt.
            pass

    if add_profile and user_profile:
        test_prompt = user_profile + "\n" + test_prompt

    return test_prompt


def build_history_index(
    user_profile_records: List[Dict[str, Any]],
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
    truncate_tokens: int = 368,
):
    """Build a BM25 index over a user's history records.

    Returns a tuple ``(bm25_model, history_list)`` where ``bm25_model``
    can be queried with a tokenised string and ``history_list`` is the
    aligned list of formatted history strings.  Returns ``(None, None)``
    on any failure so the caller can simply skip retrieval.
    """
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as e:  # pragma: no cover - import-time guard
        raise ImportError(
            "rank_bm25 is required for history retrieval; "
            "install it with `pip install rank_bm25`."
        ) from e

    try:
        for record in user_profile_records:
            for key, value in record.items():
                record[key] = get_first_k_tokens(str(value), truncate_tokens)

        history_list = [
            prompt_template[task_name]["retrieval_history"].format(**record)
            for record in user_profile_records
        ]
        tokenized_corpus = [doc.split(" ") for doc in history_list]
        bm25_model = BM25Okapi(tokenized_corpus)
        return bm25_model, history_list
    except Exception:
        return None, None
