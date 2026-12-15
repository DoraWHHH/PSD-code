"""
Train one personal LoRA adapter per user (OPPU) on top of an already
task-adapted base model.

For each user u in ``user_top_100_history.json`` the script:

1. Re-initialises a fresh LoRA module on the merged ``base_model`` +
   ``task_lora`` checkpoint.
2. Fine-tunes it on u's history records (with optional BM25-retrieved
   sub-history and / or user profile augmentation).
3. Saves the adapter to ``ckpt/<task>/k<k>-<task>-...-OPPU_LoRA-<u>``.
4. Optionally runs the held-out queries through the freshly trained
   adapter to produce a per-user output JSON for evaluation.

Example
-------
::

    python scripts/train_oppu_lora.py \\
        --task_name movie_tagging \\
        --k 1 \\
        --batch_size 16 --max_epoch 2 \\
        --task_lora ./ckpt/movie_tagging/k1-movie_tagging-Qwen3-4B-Instruct-2507-task_LoRA_ckpt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import torch
import transformers
from datasets import Dataset
from peft import PeftModel, get_peft_model
from tqdm import tqdm

# Allow ``python scripts/train_oppu_lora.py`` from the repo root.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from psd.cli import TASK_CHOICES
from psd.data import load_prompt_template, load_test_data
from psd.models import load_base_model, load_tokenizer
from psd.prompting import get_extractor
from psd.sft_examples import build_oppu_lora_examples
from psd.training.peft_setup import (
    build_lora_config,
    build_training_arguments,
    cast_norm_layers_to_float32,
    prepare_base_model_for_training,
)
from psd.training.tokenization import build_supervised_collate_map
from utils import (
    extract_citation_title,
    extract_option,
    name2taskid,
    print_trainable_parameters,
    split_batch,
)


# Tasks for which the OPPU template uses ``OPPU_input`` / ``OPPU_full``.
# The original code skipped retrieval and profile augmentation outside
# of these, so we mirror that with the ``format_flag`` switch.
_FORMAT_TASKS = {
    "movie_tagging",
    "news_categorize",
    "news_headline",
    "product_rating",
    "scholarly_title",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one personal LoRA adapter per user (OPPU)."
    )
    parser.add_argument("--model_name", type=str,
                        default="./models/Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--task_name", type=str, required=True,
                        choices=TASK_CHOICES)
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_epoch", type=int, default=2)
    parser.add_argument("--cut_off", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--add_profile", action="store_true")
    parser.add_argument("--task_lora", type=str,
                        default="./ckpt/movie_tagging/"
                                "k1-movie_tagging-Qwen3-4B-Instruct-2507-task_LoRA_ckpt",
                        help="Path to the task-level LoRA checkpoint to merge "
                             "into the base model before per-user training.")
    parser.add_argument("--access_token", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./ckpt")
    parser.add_argument("--skip_eval", action="store_true",
                        help="Train and save without running the per-user "
                             "inference pass.")
    return parser.parse_args()


def _load_test_profile(task_name: str) -> Optional[List[Dict[str, Any]]]:
    path = f"./data/{task_name}/profile_user_100.json"
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def _load_task_adapted_base(base_model, task_lora_path: str):
    """Try to merge the task-level LoRA into ``base_model``; warn on failure."""
    try:
        wrapped = PeftModel.from_pretrained(
            model=base_model, model_id=task_lora_path, is_trainable=False
        )
        merged = wrapped.merge_and_unload()
        print(f"[info] Loaded and merged task LoRA from {task_lora_path}")
        return merged
    except Exception as e:
        print(f"[warn] Could not load task LoRA from {task_lora_path}: {e}")
        print("[warn] Proceeding with the base model only.")
        return base_model


def _generate_for_user(
    *,
    model,
    tokenizer,
    user_record: Dict[str, Any],
    user_profile_text: Optional[str],
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
    args: argparse.Namespace,
) -> List[Dict[str, str]]:
    """Run the held-out queries for one user through the freshly trained adapter."""
    from rank_bm25 import BM25Okapi
    from utils import get_first_k_tokens

    extractor = get_extractor(task_name)
    bm25 = None
    history_list: List[str] = []

    if args.k > 0 and len(user_record.get("profile", [])) > 0:
        visible_history = user_record["profile"]
        for record in visible_history:
            for key in record:
                record[key] = get_first_k_tokens(str(record[key]), 368)
        history_list = [
            prompt_template[task_name]["retrieval_history"].format(**record)
            for record in visible_history
        ]
        tokenized_corpus = [doc.split(" ") for doc in history_list]
        bm25 = BM25Okapi(tokenized_corpus)

    test_question_list: List[str] = []
    question_id_list: List[str] = []
    for q in user_record["query"]:
        if task_name == "citation":
            test_article = extract_citation_title(q["input"])
            option1 = extract_option(q["input"], 1)
            option2 = extract_option(q["input"], 2)
            test_prompt = prompt_template[task_name]["prompt"].format(
                test_article, option1, option2
            )
        else:
            test_article = extractor(q["input"])
            test_prompt = prompt_template[task_name]["prompt"].format(test_article)

        if args.k > 0 and bm25 is not None:
            tokenized_query = (
                prompt_template[task_name]["retrieval_query_wokey"]
                .format(test_article)
                .split(" ")
            )
            retrieved = bm25.get_top_n(tokenized_query, history_list, n=args.k)
            test_prompt = "".join(retrieved) + "\n" + test_prompt

        if user_profile_text:
            test_prompt = user_profile_text + "\n" + test_prompt

        test_question_list.append(test_prompt)
        question_id_list.append(q["id"])

    out_list: List[str] = []
    with torch.no_grad():
        for batch in split_batch(test_question_list, 1):
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True,
                return_token_type_ids=False,
            ).to(model.device)
            with torch.autocast(device_type="cuda"):
                outputs = model.generate(
                    **inputs,
                    do_sample=True,
                    top_k=10,
                    temperature=args.temperature,
                    top_p=0.9,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    max_new_tokens=200,
                )
            out_list += tokenizer.batch_decode(outputs, skip_special_tokens=True)

    preds: List[Dict[str, str]] = []
    for idx in range(len(out_list)):
        output = out_list[idx].replace(test_question_list[idx], "")
        preds.append({"id": question_id_list[idx], "output": output})
    return preds


def main() -> None:
    args = parse_args()

    print("[info] Loading tokenizer & base model ...")
    tokenizer = load_tokenizer(args.model_name)
    base_model = load_base_model(args.model_name, "auto", tokenizer)
    print(f"[info] Hidden size: {base_model.config.hidden_size}")

    base_model = prepare_base_model_for_training(base_model)
    base_model = _load_task_adapted_base(base_model, args.task_lora)
    print_trainable_parameters(base_model)

    peft_config = build_lora_config()
    training_arguments = build_training_arguments(
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.max_epoch,
    )

    # -------- Load test users + (optional) profiles --------
    test_data = load_test_data(args.task_name)
    test_profile = _load_test_profile(args.task_name) if args.add_profile else None
    if args.add_profile and test_profile is None:
        print("[warn] Disabling --add_profile because profile file is missing.")
        args.add_profile = False

    prompt_template = load_prompt_template()
    format_flag = args.task_name in _FORMAT_TASKS

    tokenize_map = build_supervised_collate_map(
        tokenizer, cutoff_len=args.cut_off, add_eos_token=False
    )

    pred_all: List[Dict[str, str]] = []

    # -------- Per-user OPPU loop --------
    for i in tqdm(range(len(test_data)), desc="OPPU users"):
        user_record = test_data[i]
        user_profile_text = None
        if args.add_profile and test_profile and i < len(test_profile):
            user_profile_text = test_profile[i]["output"]

        # (A) Build a fresh personal adapter on top of the merged base.
        model = get_peft_model(base_model, peft_config)
        print_trainable_parameters(model)

        examples = build_oppu_lora_examples(
            user_record=user_record,
            task_name=args.task_name,
            prompt_template=prompt_template,
            k=args.k,
            add_profile=args.add_profile,
            user_profile_text=user_profile_text,
            format_flag=format_flag,
        )
        if not examples:
            print(f"[warn] User {i} has no training examples; skipping.")
            continue

        train_dataset = Dataset.from_list(examples)
        train_dataset = train_dataset.map(tokenize_map).shuffle()

        trainer = transformers.Trainer(
            model=model,
            train_dataset=train_dataset,
            args=training_arguments,
            data_collator=transformers.DataCollatorForSeq2Seq(
                tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
            ),
        )
        cast_norm_layers_to_float32(trainer.model)
        model.config.use_cache = False
        trainer.train()

        # Save personal adapter.
        output_name = (
            f"{args.output_dir}/{args.task_name}/"
            f"k{args.k}-{args.task_name}-Qwen3-4B-Instruct-2507-OPPU_LoRA-{i}"
        )
        os.makedirs(os.path.dirname(output_name), exist_ok=True)
        model.save_pretrained(output_name)

        # (B) Optional inference for this user.
        if not args.skip_eval:
            model.eval()
            model.config.use_cache = True
            pred_all.extend(
                _generate_for_user(
                    model=model,
                    tokenizer=tokenizer,
                    user_record=user_record,
                    user_profile_text=user_profile_text,
                    task_name=args.task_name,
                    prompt_template=prompt_template,
                    args=args,
                )
            )

    # -------- Persist aggregated predictions --------
    if pred_all:
        output_dir = f"./output/{args.k}"
        os.makedirs(output_dir, exist_ok=True)
        profile_suffix = "-profile" if args.add_profile else ""
        output_path = (
            f"{output_dir}/output-OPPU-k{args.k}-{args.task_name}-{args.task_name}-"
            f"Qwen3-4B-Instruct-2507{profile_suffix}.json"
        )
        with open(output_path, "w") as f:
            json.dump(
                {
                    "task": name2taskid.get(args.task_name, args.task_name),
                    "golds": pred_all,
                    "model": args.model_name,
                },
                f, indent=4,
            )
        print(f"[done] Eval output -> {output_path}")


if __name__ == "__main__":
    main()
