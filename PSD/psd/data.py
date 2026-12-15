"""
Lightweight data loaders for prompt templates, test data and user profiles.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple


def load_prompt_template(path: str = "./prompt/prompt.json") -> Dict[str, Any]:
    """Load the per-task prompt template JSON."""
    with open(path, "r") as f:
        return json.load(f)


def load_test_data(task_name: str, base_dir: str = "./data") -> List[Dict[str, Any]]:
    """Load the per-user test split (top-100 history) for a task."""
    data_path = f"{base_dir}/{task_name}/user_top_100_history.json"
    with open(data_path, "r") as f:
        return json.load(f)


def load_profile_data(
    task_name: str, base_dir: str = "./data"
) -> Optional[List[Dict[str, Any]]]:
    """Load ``profile_user_100.json`` if present, else return None."""
    profile_path = f"{base_dir}/{task_name}/profile_user_100.json"
    if not os.path.exists(profile_path):
        return None
    with open(profile_path, "r") as f:
        return json.load(f)


def resolve_user_range(
    test_data: List[Dict[str, Any]], start_user: int, end_user: Optional[int]
) -> Tuple[int, int]:
    """Clamp ``[start_user, end_user]`` to the available test set."""
    if end_user is None:
        end_user = len(test_data) - 1
    end_user = min(end_user, len(test_data) - 1)
    return start_user, end_user
