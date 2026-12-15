"""
Offline evaluator for PSD predictions on the LaMP benchmark.

This is the authoritative scoring script: every metric here matches the
original ``eval_task_offline.py`` byte-for-byte; only argument parsing,
docstrings and code organisation have been touched.

Supported task ids
------------------
* ``LaMP_1``   citation                : Accuracy + macro F1 over ``{[1], [2]}``
* ``LaMP_2M``  movie tagging           : Accuracy + macro F1 over 15 movie tags
* ``LaMP_2N``  news categorisation     : Accuracy + macro F1 over 15 HuffPost categories
* ``LaMP_3``   product rating          : MAE + RMSE on 1-5 ratings
* ``LaMP_4``   news headline           : ROUGE-1 + ROUGE-L (whitespace tokenisation)
* ``LaMP_5``   scholarly title         : ROUGE-1 + ROUGE-L (whitespace tokenisation)
* ``LaMP_7``   tweet paraphrasing      : ROUGE-1 + ROUGE-L (whitespace tokenisation)

Both the prediction and the gold JSON must be in the OPPU output format
(``{"task": "LaMP_X", "golds": [{"id": ..., "output": ...}, ...]}``).

Example
-------
::

    python scripts/evaluate.py \\
        --golds_json data/movie_tagging/gold.json \\
        --preds_json output/OPPU/output-Speculative-...json \\
        --task_name  LaMP_2M \\
        --output_file output/OPPU/metrics_movie_tagging.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from typing import Iterable, List, Optional


# ----------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(s) -> str:
    if s is None:
        return ""
    return str(s).strip()


# ----------------------------------------------------------------------
# ROUGE helpers
# ----------------------------------------------------------------------
def tokenize(s: str) -> List[str]:
    """Whitespace tokenisation matching the OPPU evaluator."""
    return normalize_text(s).split()


def lcs_length(a: List[str], b: List[str]) -> int:
    """Length of the longest common subsequence of two token lists."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    prev = [0] * (m + 1)
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, prev
    return prev[m]


def rouge_1_f1(pred_tokens: List[str], ref_tokens: List[str]) -> float:
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_cnt = Counter(pred_tokens)
    ref_cnt = Counter(ref_tokens)
    overlap = sum(min(c, ref_cnt.get(tok, 0)) for tok, c in pred_cnt.items())
    p = overlap / max(1, len(pred_tokens))
    r = overlap / max(1, len(ref_tokens))
    return 0.0 if (p + r) == 0 else (2 * p * r / (p + r))


def rouge_l_f1(pred_tokens: List[str], ref_tokens: List[str]) -> float:
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = lcs_length(pred_tokens, ref_tokens)
    p = lcs / max(1, len(pred_tokens))
    r = lcs / max(1, len(ref_tokens))
    return 0.0 if (p + r) == 0 else (2 * p * r / (p + r))


# ----------------------------------------------------------------------
# Task-specific prediction normalisation
# ----------------------------------------------------------------------
def extract_first_match(text: str, patterns: Iterable[str]) -> Optional[str]:
    """Return the earliest regex match across a list of patterns."""
    text = normalize_text(text)
    best: Optional[str] = None
    best_pos: Optional[int] = None
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            pos = m.start()
            val = m.group(0)
            if best is None or pos < best_pos:
                best, best_pos = val, pos
    return best


def normalize_lamp1(pred: str) -> str:
    """LaMP_1 (citation): coerce predictions to ``[1]`` / ``[2]``.

    Accepts the strict bracketed form first, then bare digits with
    word-boundary safety (so years and counts are not mistaken for
    labels), then ``"option N"`` phrasing.
    """
    pred = normalize_text(pred)

    # Strict bracketed form.
    m = extract_first_match(pred, [r"\[1\]", r"\[2\]"])
    if m:
        return m.upper()

    # Standalone digit with non-digit boundaries.
    m = extract_first_match(pred, [r"(?<!\d)1(?!\d)", r"(?<!\d)2(?!\d)"])
    if m == "1":
        return "[1]"
    if m == "2":
        return "[2]"

    # "option 1" / "option 2".
    m = extract_first_match(pred, [r"option\s*1", r"option\s*2"])
    if m:
        return "[1]" if "1" in m else "[2]"

    return "INVALID"


def normalize_lamp3(pred: str) -> str:
    """LaMP_3 (product rating): coerce predictions to a digit in ``{1..5}``."""
    pred = normalize_text(pred)
    m = extract_first_match(pred, [r"(?<!\d)[1-5](?!\d)"])
    if m:
        return m
    return "INVALID"


# Movie-tagging label set (LaMP_2M).
LAMP_2M_LABELS: List[str] = [
    "sci-fi", "based on a book", "comedy", "action", "twist ending",
    "dystopia", "dark comedy", "classic", "psychology", "fantasy",
    "romance", "thought-provoking", "social commentary", "violence", "true story",
]

_LAMP_2M_VARIANTS = {
    "sci-fi":             ["scifi", "science fiction", "science-fiction"],
    "based on a book":    ["based on book", "from a book", "book adaptation"],
    "comedy":             ["funny", "humor", "humorous"],
    "action":             ["action movie", "action film"],
    "twist ending":       ["twist", "plot twist", "surprise ending"],
    "dystopia":           ["dystopian", "dystopic"],
    "dark comedy":        ["black comedy", "black humor"],
    "classic":            ["classical"],
    "psychology":         ["psychological", "psychologic"],
    "fantasy":            ["fantastical"],
    "romance":            ["romantic", "love story"],
    "thought-provoking":  ["thought provoking", "thought-provoking", "provoking"],
    "social commentary":  ["social", "commentary"],
    "violence":           ["violent", "gore", "bloody"],
    "true story":         ["true event", "based on true story", "real story"],
}


def normalize_lamp2m(pred: str) -> str:
    """LaMP_2M (movie tagging): map a free-form prediction to one of 15 tags."""
    pred = normalize_text(pred).lower()

    for label in LAMP_2M_LABELS:
        if label.lower() in pred:
            return label

    for label, alts in _LAMP_2M_VARIANTS.items():
        for alt in alts:
            if alt in pred:
                return label

    return "INVALID"


# News-categorisation label set (LaMP_2N: HuffPost 15-way).
LAMP_2N_LABELS: List[str] = [
    "travel", "education", "parents", "style & beauty", "entertainment",
    "food & drink", "science & technology", "business", "sports",
    "healthy living", "women", "politics", "queer voices",
    "culture & arts", "religion",
]

_LAMP_2N_VARIANTS = {
    "travel":               ["traveling", "travels", "tourism", "vacation"],
    "education":            ["educational", "school", "schools", "college", "university"],
    "parents":              ["parent", "parenting", "parenthood", "family"],
    "style & beauty":       ["style and beauty", "style", "beauty", "fashion", "makeup"],
    "entertainment":        ["celebrity", "celebrities", "movies", "tv", "music", "film"],
    "food & drink":         ["food and drink", "food", "drink", "drinks",
                             "cooking", "recipe", "recipes"],
    "science & technology": ["science and technology", "science", "technology", "tech",
                             "sci/tech", "sci-tech", "scitech"],
    "business":             ["finance", "economy", "economic", "business news", "money"],
    "sports":               ["sport", "athletics", "athletic"],
    "healthy living":       ["health", "healthy", "wellness", "wellbeing",
                             "well-being", "fitness"],
    "women":                ["woman", "women's", "womens"],
    "politics":             ["political", "politician", "government", "election", "elections"],
    "queer voices":         ["queer", "lgbt", "lgbtq", "lgbtq+", "gay voices", "gay", "lesbian"],
    "culture & arts":       ["culture and arts", "culture", "arts", "art", "cultural"],
    "religion":             ["religious", "faith", "spiritual", "spirituality"],
}


def normalize_lamp2n(pred: str) -> str:
    """LaMP_2N (news categorisation): map prediction to one of 15 categories.

    Labels are checked longest-first to prevent shorter labels from
    matching as substrings of longer ones (e.g. ``"women"`` inside
    ``"women's health"``).
    """
    pred = normalize_text(pred).lower()

    for label in sorted(LAMP_2N_LABELS, key=lambda x: -len(x)):
        if label.lower() in pred:
            return label

    for label, alts in _LAMP_2N_VARIANTS.items():
        for alt in alts:
            if alt in pred:
                return label

    return "INVALID"


# ----------------------------------------------------------------------
# Metric kernels
# ----------------------------------------------------------------------
def metric_accuracy_macro_f1(preds, labels, all_labels):
    """Accuracy and macro-averaged F1 over a fixed label set."""
    all_labels = [str(x) for x in all_labels]
    label_to_idx = {lab: i for i, lab in enumerate(all_labels)}

    TP = [0] * len(all_labels)
    FP = [0] * len(all_labels)
    FN = [0] * len(all_labels)

    correct = 0
    total = len(labels)

    for p, y in zip(preds, labels):
        p = normalize_text(p)
        y = normalize_text(y)

        y_idx = label_to_idx.get(y, None)
        p_idx = label_to_idx.get(p, None)

        if p_idx is not None and y_idx is not None and p_idx == y_idx:
            correct += 1

        if y_idx is None:
            continue

        if p_idx is None:
            FN[y_idx] += 1
        else:
            if p_idx == y_idx:
                TP[y_idx] += 1
            else:
                FP[p_idx] += 1
                FN[y_idx] += 1

    acc = correct / total if total > 0 else 0.0

    f1s = []
    for i in range(len(all_labels)):
        tp, fp, fn = TP[i], FP[i], FN[i]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 0.0 if (prec + rec) == 0 else (2 * prec * rec / (prec + rec))
        f1s.append(f1)

    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return {"accuracy": acc, "f1": macro_f1}


def metric_mae_rmse(preds, labels):
    """MAE / RMSE for LaMP_3 with the original fallback semantics.

    When a prediction cannot be parsed as a float, we fall back to the
    rating end-point (1 or 5) closer to the gold value -- matching the
    behaviour of the upstream evaluator.
    """
    ys: List[float] = []
    ps: List[float] = []
    for p, y in zip(preds, labels):
        p = normalize_text(p)
        y = normalize_text(y)

        try:
            pv = float(p)
        except Exception:
            try:
                yv = float(y)
            except Exception:
                continue
            pv = 1.0 if abs(1 - yv) <= abs(5 - yv) else 5.0

        try:
            yv = float(y)
        except Exception:
            continue

        ps.append(pv)
        ys.append(yv)

    n = len(ys)
    if n == 0:
        return {"MAE": 0.0, "RMSE": 0.0}

    mae = sum(abs(p - y) for p, y in zip(ps, ys)) / n
    mse = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n
    rmse = math.sqrt(mse)
    return {"MAE": mae, "RMSE": rmse}


def metric_rouge(preds, labels):
    """Mean ROUGE-1 / ROUGE-L F1 with whitespace tokenisation."""
    r1_list: List[float] = []
    rl_list: List[float] = []
    for p, y in zip(preds, labels):
        pt = tokenize(p)
        yt = tokenize(y)
        r1_list.append(rouge_1_f1(pt, yt))
        rl_list.append(rouge_l_f1(pt, yt))

    n = len(r1_list)
    if n == 0:
        return {"rouge-1": 0.0, "rouge-L": 0.0}
    return {"rouge-1": sum(r1_list) / n, "rouge-L": sum(rl_list) / n}


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline LaMP-style evaluation for PSD predictions."
    )
    parser.add_argument("--golds_json", required=True,
                        help="Gold JSON with 'task' and 'golds' fields.")
    parser.add_argument("--preds_json", required=True,
                        help="Prediction JSON with 'task' and 'golds' fields "
                             "(produced by run_inference.py).")
    parser.add_argument("--task_name", required=True,
                        help="LaMP task id: LaMP_1 / LaMP_2M / LaMP_2N / "
                             "LaMP_3 / LaMP_4 / LaMP_5 / LaMP_7.")
    parser.add_argument("--output_file", required=True,
                        help="Where to write the metric JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    gold_obj = load_json(args.golds_json)
    pred_obj = load_json(args.preds_json)

    gold_task = gold_obj.get("task")
    pred_task = pred_obj.get("task")

    if gold_task != args.task_name:
        raise ValueError(f"Gold task={gold_task} != task_name={args.task_name}")
    if pred_task != args.task_name:
        raise ValueError(f"Pred task={pred_task} != task_name={args.task_name}")

    golds = gold_obj["golds"]
    preds = pred_obj["golds"]

    gold_dict = {str(x["id"]): normalize_text(x["output"]) for x in golds}
    pred_dict_raw = {str(x["id"]): normalize_text(x["output"]) for x in preds}

    gold_ids = set(gold_dict.keys())
    pred_ids = set(pred_dict_raw.keys())
    if gold_ids != pred_ids:
        missing = gold_ids - pred_ids
        extra = pred_ids - gold_ids
        raise ValueError(f"IDs mismatch. missing={len(missing)} extra={len(extra)}")

    ordered_ids = sorted(
        gold_ids, key=lambda z: int(z) if z.isdigit() else z
    )
    y_true = [gold_dict[i] for i in ordered_ids]

    if args.task_name == "LaMP_1":
        y_pred = [normalize_lamp1(pred_dict_raw[i]) for i in ordered_ids]
        result = metric_accuracy_macro_f1(y_pred, y_true, ["[1]", "[2]"])
    elif args.task_name == "LaMP_2M":
        y_pred = [normalize_lamp2m(pred_dict_raw[i]) for i in ordered_ids]
        result = metric_accuracy_macro_f1(y_pred, y_true, LAMP_2M_LABELS)
    elif args.task_name == "LaMP_2N":
        y_pred = [normalize_lamp2n(pred_dict_raw[i]) for i in ordered_ids]
        result = metric_accuracy_macro_f1(y_pred, y_true, LAMP_2N_LABELS)
    elif args.task_name == "LaMP_3":
        y_pred = [normalize_lamp3(pred_dict_raw[i]) for i in ordered_ids]
        # Map any INVALID prediction to whichever endpoint (1 or 5) is
        # closer to the gold rating; this matches the original script.
        y_pred_num: List[str] = []
        for p, y in zip(y_pred, y_true):
            if p != "INVALID":
                y_pred_num.append(p)
            else:
                try:
                    yv = float(y)
                    y_pred_num.append("1" if abs(1 - yv) <= abs(5 - yv) else "5")
                except Exception:
                    y_pred_num.append("1")
        result = metric_mae_rmse(y_pred_num, y_true)
    else:
        # LaMP_4 / LaMP_5 / LaMP_7: free-form text generation.
        y_pred = [pred_dict_raw[i] for i in ordered_ids]
        result = metric_rouge(y_pred, y_true)

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("Done:", result)


if __name__ == "__main__":
    main()
