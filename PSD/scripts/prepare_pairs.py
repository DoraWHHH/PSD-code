"""Generate draft and target responses for held-out annotation queries."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psd.models import load_tokenizer, load_base_model, load_target_model, load_user_lora, merge_task_lora


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for key in ("input_jsonl", "output_jsonl", "draft", "target"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--task_lora")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    tok = load_tokenizer(args.draft)
    if tok.get_vocab() != load_tokenizer(args.target).get_vocab():
        raise ValueError("Use one tokenizer vocabulary per model pair")
    base = load_base_model(args.draft, args.device, tok)
    if args.task_lora:
        base = merge_task_lora(base, args.task_lora)
    target = load_target_model(args.target, tok)
    last = draft = None
    with open(args.input_jsonl) as src, open(args.output_jsonl, "x") as dst:
        for line in src:
            row = json.loads(line)
            if not row["adapter"]:
                raise ValueError("A user adapter is required")
            if last != row["adapter"]:
                del draft
                draft = load_user_lora(base, row["adapter"])
                last = row["adapter"]
            prompt = row.get("prompt", row["query"])
            inputs = tok.encode(prompt, return_tensors="pt")
            for name, model, temp, top_p in (("draft",draft,0.3,1.),("target",target,0.7,0.95)):
                output = model.generate(input_ids=inputs.to(model.device), do_sample=True,
                    temperature=temp, top_p=top_p, top_k=0, max_new_tokens=128,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                ids = output[0, inputs.size(1):].tolist()
                if ids and ids[-1] == tok.eos_token_id:
                    ids.pop()
                if not ids:
                    raise ValueError("Empty response")
                row[name] = tok.decode(ids, skip_special_tokens=True)
                if name == "draft":
                    row["draft_ids"] = ids
            dst.write(json.dumps(row) + "\n")
            dst.flush()


if __name__ == "__main__":
    main()
