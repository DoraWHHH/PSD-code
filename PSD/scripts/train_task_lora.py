"""
Train a task-level LoRA adapter on the ``user_others`` split.

The task-level adapter (``Theta_task`` in the paper's notation)
captures generic task ability and is later either merged into the
base model before per-user OPPU training or used directly as the
task-only baseline.

Example
-------
::

    python scripts/train_task_lora.py \\
        --task_name product_rating \\
        --k 0 \\
        --batch_size 4 \\
        --max_epoch 3 \\
        --cut_off 2048 \\
        --temperature 0.1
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
from peft import get_peft_model
from tqdm import tqdm

# Allow ``python scripts/train_task_lora.py`` from the repo root.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from psd.cli import TASK_CHOICES
from psd.data import load_prompt_template
from psd.models import load_base_model, load_tokenizer
from psd.sft_examples import build_task_lora_examples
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
from psd.prompting import get_extractor


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a task-level LoRA adapter on the user_others split."
    )
    parser.add_argument("--model_name", type=str,
                        default="./models/Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--task_name", type=str, required=True,
                        choices=TASK_CHOICES)
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_epoch", type=int, default=3)
    parser.add_argument("--cut_off", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--add_profile", action="store_true")
    parser.add_argument("--access_token", type=str, default=None,
                        help="HuggingFace access token, if needed.")
    parser.add_argument("--output_dir", type=str, default="./ckpt")
    parser.add_argument("--skip_eval", action="store_true",
                        help="Train and save without running the inference pass.")
    return parser.parse_args()


# ----------------------------------------------------------------------
# Data loaders local to this script
# ----------------------------------------------------------------------
def _load_users_split(task_name: str, split_name: str) -> Optional[List[Dict[str, Any]]]:
    path = f"./data/{task_name}/{split_name}.json"
    if not os.path.exists(path):
        print(f"[warn] {path} not found.")
        return None
    with open(path, "r") as f:
        return json.load(f)


def _load_profiles(task_name: str, split: str) -> Optional[List[Dict[str, Any]]]:
    path = f"./data/{task_name}/profile_user_{split}.json"
    if not os.path.exists(path):
        print(f"[warn] {path} not found.")
        return None
    with open(path, "r") as f:
        return json.load(f)


# ----------------------------------------------------------------------
# Eval pass (optional)
# ----------------------------------------------------------------------
def run_inference_eval(
    *,
    model,
    tokenizer,
    test_data: List[Dict[str, Any]],
    test_profile: Optional[List[Dict[str, Any]]],
    task_name: str,
    prompt_template: Dict[str, Dict[str, str]],
    args: argparse.Namespace,
) -> List[Dict[str, str]]:
    """Run the same inference loop as the original script for parity."""
    from rank_bm25 import BM25Okapi
    from utils import get_first_k_tokens

    extractor = get_extractor(task_name)
    pred_all: List[Dict[str, str]] = []

    for i in tqdm(range(len(test_data)), desc="Eval users"):
        profile_text = None
        if args.add_profile and test_profile and i < len(test_profile):
            profile_text = test_profile[i]["output"]

        bm25 = None
        history_list: List[str] = []
        if args.k > 0 and len(test_data[i].get("profile", [])) > 0:
            visible_history = test_data[i]["profile"]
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

        for q in test_data[i]["query"]:
            if task_name == "citation":
                test_article = extract_citation_title(q["input"])
                option1 = extract_option(q["input"], 1)
                option2 = extract_option(q["input"], 2)
                test_prompt = prompt_template[task_name]["prompt"].format(
                    test_article, option1, option2
                )
            else:
                test_article = extractor(q["input"])
                test_prompt = prompt_template[task_name]["prompt"].format(
                    test_article
                )

            if args.k > 0 and bm25 is not None:
                tokenized_query = (
                    prompt_template[task_name]["retrieval_query_wokey"]
                    .format(test_article)
                    .split(" ")
                )
                retrieved = bm25.get_top_n(tokenized_query, history_list, n=args.k)
                test_prompt = "".join(retrieved) + "\n" + test_prompt

            if profile_text:
                test_prompt = profile_text + "\n" + test_prompt

            test_question_list.append(test_prompt)
            question_id_list.append(q["id"])

        # Inference (batch size 1 to match the original script).
        out_list: List[str] = []
        with torch.no_grad():
            for batch in split_batch(test_question_list, 1):
                inputs = tokenizer(
                    batch, return_tensors="pt", padding=True,
                    return_token_type_ids=False,
                )
                inputs = inputs.to(model.device)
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

        for idx in range(len(out_list)):
            output = out_list[idx].replace(test_question_list[idx], "")
            pred_all.append({"id": question_id_list[idx], "output": output})

    return pred_all


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    print("[info] Loading tokenizer & base model ...")
    tokenizer = load_tokenizer(args.model_name)
    base_model = load_base_model(args.model_name, "auto", tokenizer)
    print(f"[info] Hidden size: {getattr(base_model.config, 'text_config', base_model.config).hidden_size}, "
          f"Layers: {getattr(base_model.config, 'num_hidden_layers', '?')}")

    base_model = prepare_base_model_for_training(base_model)

    peft_config = build_lora_config()
    print(f"[info] LoRA target modules: {peft_config.target_modules}")

    training_arguments = build_training_arguments(
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.max_epoch,
    )

    # -------- Load splits --------
    train_users = _load_users_split(args.task_name, "user_others") or []
    test_data = _load_users_split(args.task_name, "user_top_100_history") or []
    print(f"[info] Train users: {len(train_users)}, "
          f"Test users: {len(test_data)}")

    prompt_template = load_prompt_template()

    train_profile = None
    test_profile = None
    if args.add_profile:
        train_profile = _load_profiles(args.task_name, "others")
        test_profile = _load_profiles(args.task_name, "100")
        if train_profile is None or test_profile is None:
            print("[warn] Disabling --add_profile because profile files are missing.")
            args.add_profile = False

    # -------- Build training data --------
    examples: List[Dict[str, str]] = []
    if train_users:
        examples = build_task_lora_examples(
            train_users=train_users,
            task_name=args.task_name,
            prompt_template=prompt_template,
            k=args.k,
            add_profile=args.add_profile,
            train_profile=train_profile,
        )
    print(f"[info] Total training examples: {len(examples)}")

    # -------- Train --------
    model = get_peft_model(base_model, peft_config)
    print_trainable_parameters(model)

    if examples:
        train_dataset = Dataset.from_list(examples)
        tokenize_map = build_supervised_collate_map(
            tokenizer, cutoff_len=args.cut_off, add_eos_token=False
        )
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

        # -------- Save --------
        suffix = "-profile-task_LoRA_ckpt" if args.add_profile else "-task_LoRA_ckpt"
        output_name = (
            f"{args.output_dir}/{args.task_name}/"
            f"k{args.k}-{args.task_name}-{os.path.basename(args.model_name.rstrip(chr(47)))}{suffix}"
        )
        os.makedirs(os.path.dirname(output_name), exist_ok=True)
        model.save_pretrained(output_name)
        print(f"[done] Adapter saved to {output_name}")

    # -------- Optional evaluation --------
    if args.skip_eval or not test_data:
        print("[info] Skipping evaluation pass.")
        return

    model.eval()
    model.config.use_cache = True

    pred_all = run_inference_eval(
        model=model,
        tokenizer=tokenizer,
        test_data=test_data,
        test_profile=test_profile,
        task_name=args.task_name,
        prompt_template=prompt_template,
        args=args,
    )

    output_dir = f"./output/{args.k}"
    os.makedirs(output_dir, exist_ok=True)
    profile_suffix = "-profile" if args.add_profile else ""
    output_path = (
        f"{output_dir}/output-task-k{args.k}-{args.task_name}-{args.task_name}-"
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
