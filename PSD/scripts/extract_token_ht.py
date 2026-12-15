"""
Extract per-token hidden states from the target model.

Each line of the input file is one dialogue / passage; for every line
the script

1. tokenises the text,
2. forwards it through the target LM with ``output_hidden_states=True``,
3. picks the last hidden layer, and
4. saves a ``(seq_len, hidden_dim)`` numpy array per example to
   ``<ht_dir>/ht_<idx>.npy``.

A JSONL index file is produced in parallel where each line records the
example's ``dialog_id``, decoded ``tokens``, and the corresponding
``ht_file`` name.  The output of this script is the input expected by
``scripts/train_mlp_classifier.py`` (after a labelling step that
attaches the per-token ``score`` field).

Example
-------
::

    CUDA_VISIBLE_DEVICES=0 python scripts/extract_token_ht.py \\
        --input_file fact_texts.txt \\
        --model_path /path/to/Qwen3-30B-A3B-Instruct-2507 \\
        --output_jsonl data/dialogs_fact.jsonl \\
        --ht_dir data/hts_fact
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract last-layer hidden states for MLP-router training."
    )
    parser.add_argument("--input_file", type=str, required=True,
                        help="Plain-text file: one dialogue / passage per line.")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the target LM whose hidden states "
                             "feed the MLP router.")
    parser.add_argument("--output_jsonl", type=str,
                        default="data/dialogs.jsonl",
                        help="JSONL index file mapping dialog_id -> ht_file.")
    parser.add_argument("--ht_dir", type=str, default="data/hts",
                        help="Directory under which per-example .npy files "
                             "are written.")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Forward-pass precision for the target model.")
    parser.add_argument("--log_every", type=int, default=50)
    return parser.parse_args()


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def main() -> None:
    args = parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)
    os.makedirs(args.ht_dir, exist_ok=True)

    # ---- Read input ----
    with open(args.input_file, "r", encoding="utf-8") as f:
        raw_text = f.read()
    dialogs = [d.strip() for d in raw_text.split("\n") if d.strip()]
    print(f"[info] Loaded {len(dialogs)} dialogues from {args.input_file}")

    # ---- Load model ----
    print(f"[info] Loading tokenizer + model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=_DTYPE_MAP[args.dtype]
    )
    model.to(args.device)
    model.eval()

    # ---- Extract & dump ----
    with open(args.output_jsonl, "w", encoding="utf-8") as jsonl_f:
        for idx, dialog in enumerate(dialogs, start=1):
            dialog_text = dialog.replace("\n", " ")
            inputs = tokenizer(dialog_text, return_tensors="pt")
            input_ids = inputs["input_ids"].to(args.device)

            with torch.no_grad():
                # Use ``model.model`` to get the inner causal-LM module
                # whose forward returns hidden states without the LM head.
                outputs = model.model.forward(
                    input_ids, output_hidden_states=True
                )
                last_hidden = outputs.hidden_states[-1]    # (1, seq_len, hidden_dim)

            last_hidden_np = last_hidden.squeeze(0).cpu().numpy()
            ht_file_name = f"ht_{idx}.npy"
            np.save(os.path.join(args.ht_dir, ht_file_name), last_hidden_np)

            tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
            jsonl_f.write(json.dumps({
                "dialog_id": idx,
                "tokens": tokens,
                "ht_file": ht_file_name,
            }) + "\n")

            if idx % args.log_every == 0 or idx == len(dialogs):
                print(f"[info] Processed {idx}/{len(dialogs)} dialogues")

    print(f"[done] JSONL -> {args.output_jsonl}")
    print(f"[done] Hidden states -> {args.ht_dir}")


if __name__ == "__main__":
    main()
