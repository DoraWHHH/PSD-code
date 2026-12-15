"""Run PSD, CoPE or OPPU over a user split."""
from __future__ import annotations

import os
import sys
import time
import traceback
import warnings as _warnings
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm

# Suppress noisy library warnings.
_warnings.filterwarnings("ignore")

# Make the package importable when this script is run via `python scripts/run_inference.py`.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from psd.cli import (
    build_arg_parser,
    describe_run_mode,
    print_run_banner,
    resolve_deprecated_aliases,
)
from psd.data import load_prompt_template, load_profile_data, load_test_data, resolve_user_range
from psd.decoders import cope_generate, standard_generate
from psd.generator import RelaxedSpeculativeGenerator
from psd.logging_utils import (
    FlopsStats,
    LatencyStats,
    print_flops_report,
    print_latency_report,
    save_lambda_log,
)
from psd.models import (
    get_target_model_dims,
    load_base_model,
    load_mlp_classifier,
    load_target_model,
    load_tokenizer,
    load_user_lora,
    merge_task_lora,
)
from psd.prompting import build_history_index, build_prompt
from utils import name2taskid


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _resolve_lora_paths(args) -> Dict[str, str]:
    lora_suffix = "-OPPU_LoRA" if not args.use_dpo_model else "-OPPU_DPO_LoRA"
    task_lora_path = (
        f"{args.task_lora_dir}/{args.task_name}/"
        f"k{args.k}-{args.task_name}-{os.path.basename(args.model_name.rstrip(chr(47)))}-task_LoRA_ckpt"
    )
    return {"task_lora": task_lora_path, "lora_suffix": lora_suffix}


def _user_lora_path(args, lora_suffix: str, user_id: int) -> str:
    return (
        f"{args.oppu_lora_dir}/{args.task_name}/"
        f"k{args.k}-{args.task_name}-{os.path.basename(args.model_name.rstrip(chr(47)))}{lora_suffix}-{user_id}"
    )


def _build_log_args_dict(args) -> Dict[str, Any]:
    return {
        "static_lambda": args.static_lambda,
        "no_logic_gate": args.no_logic_gate,
        "no_user_lora": args.no_user_lora,
        "mlp_layer_idx": args.mlp_layer_idx,
        "lambda_max": args.lambda_max,
        "lambda_min": args.lambda_min,
        "confidence_threshold": args.confidence_threshold,
        "lookahead_k": args.lookahead_k,
        "entropy_gate_gamma": args.entropy_gate_gamma,
        "entropy_gate_beta": args.entropy_gate_beta,
        "entropy_gate_warmup": args.entropy_gate_warmup,
        "no_entropy_gate": args.no_entropy_gate,
    }


def _build_output_filename(args, output_dir: str) -> str:
    profile_suffix = "_profile" if args.add_profile else ""
    dpo_suffix = "_dpo" if args.use_dpo_model else ""

    if args.use_speculative:
        mode_suffix = "_speculative"
        if args.static_lambda:
            mode_suffix += f"_static_lambda{args.lambda_max}"
        if args.no_entropy_gate:
            mode_suffix += "_no_entropygate"
        if args.no_user_lora:
            mode_suffix += "_no_userlora"
        mode_suffix += f"_k{args.lookahead_k}_seed{args.seed}_T{args.temperature}"
        mode_suffix += f"_eg{args.entropy_gate_gamma}"
        if args.benchmark:
            mode_suffix += "_benchmark"
        if args.mlp_layer_idx != -1:
            mode_suffix += f"_layer{args.mlp_layer_idx}"
    elif args.use_baseline_only:
        mode_suffix = "_baseline"
    else:
        mode_suffix = ""

    method_tag = (
        "Speculative" if args.use_speculative
        else ("OPPU" if args.use_baseline_only else "CoPE")
    )

    return (
        f"{output_dir}/output-"
        f"{method_tag}-k{args.k}-{args.task_name}-{os.path.basename(args.model_name.rstrip(chr(47)))}"
        f"{profile_suffix}{dpo_suffix}{mode_suffix}.json"
    )


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args = resolve_deprecated_aliases(args)
    if args.benchmark:
        if not args.use_speculative or args.save_lambda_log:
            raise ValueError("Benchmark requires PSD without trace logging")
        args.measure_latency = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print_run_banner(args)

    # ---- 1) Tokenizer ----
    print("\n1. Loading tokenizer...")
    tokenizer = load_tokenizer(args.model_name)

    # ---- 2) Base model ----
    print("\n2. Loading base model...")
    base_model = load_base_model(args.model_name, args.device, tokenizer)

    # ---- 3) Task LoRA ----
    print("\n3. Loading task LoRA...")
    paths = _resolve_lora_paths(args)
    if not args.task_lora and os.path.isdir(paths["task_lora"]):
        args.task_lora = paths["task_lora"]
    if args.task_lora and not args.no_user_lora:
        base_model = merge_task_lora(base_model, args.task_lora)
    base_model.eval()

    # ---- 4) Target model (speculative only) ----
    target_model = None
    mlp_classifier = None

    if args.use_speculative:
        print("\n4. Loading target model (verifier) for speculative decoding...")
        try:
            if load_tokenizer(args.target_model_path).get_vocab() != tokenizer.get_vocab():
                raise ValueError("Draft and target token IDs must match")
            target_model = load_target_model(args.target_model_path, tokenizer)
            print(f"   [ok]   Target model loaded from {args.target_model_path}")
            hidden_dim, num_layers = get_target_model_dims(target_model)
            print(f"   [ok]   Target model hidden_size: {hidden_dim}")
            print(f"   [ok]   Target model has {num_layers} layers "
                  f"(use --mlp_layer_idx 0 to {num_layers - 1})")
        except Exception as e:  # pragma: no cover - environment-specific
            print(f"   [err]  Failed to load target model: {e}")
            sys.exit(1)

        # ---- 5) MLP classifier ----
        if args.static_lambda:
            print("\n5. Skipping MLP classifier (static lambda mode).")
        else:
            print("\n5. Loading MLP classifier for dynamic lambda...")
            try:
                mlp_classifier = load_mlp_classifier(
                    classifier_path=args.mlp_classifier_path,
                    input_dim=hidden_dim,
                    backbone=target_model.config.model_type,
                    projection_seed=args.projection_seed,
                    device=args.device,
                )
                print(f"   [ok]   MLP classifier loaded from {args.mlp_classifier_path}")
                print(f"   [ok]   MLP dtype: {next(mlp_classifier.parameters()).dtype}")
            except Exception as e:  # pragma: no cover
                print(f"   [err]  Failed to load MLP classifier: {e}")
                sys.exit(1)
    else:
        print("\n4. Skipping target model (not in speculative mode)")

    # ---- 6) Test data ----
    print("\n6. Loading test data...")
    prompt_template = load_prompt_template()
    test_data = load_test_data(args.task_name)
    args.start_user, args.end_user = resolve_user_range(
        test_data, args.start_user, args.end_user
    )
    profile_data = load_profile_data(args.task_name) if args.add_profile else None

    # ---- 7) Inference loop ----
    print("\n7. Running inference...")
    all_predictions: List[Dict[str, Any]] = []
    failed_users: List[int] = []
    successful_users: List[int] = []

    latency_stats = LatencyStats()
    benchmark = []
    flops_stats = FlopsStats()

    for user_id in tqdm(
        range(args.start_user, args.end_user + 1),
        desc="Processing users",
    ):
        oppu_lora_path = _user_lora_path(args, paths["lora_suffix"], user_id)

        if not os.path.exists(oppu_lora_path) and not args.no_user_lora:
            failed_users.append(user_id)
            continue

        try:
            if args.no_user_lora:
                user_model = base_model
                print(f"\n   User {user_id}: using base model (no user LoRA)")
            else:
                user_model = load_user_lora(base_model, oppu_lora_path)

            generator = None
            if args.use_speculative:
                log_filepath = None
                if args.save_lambda_log:
                    log_dir = os.path.dirname(args.save_lambda_log)
                    if log_dir:
                        os.makedirs(log_dir, exist_ok=True)
                    base_log_name = os.path.splitext(
                        os.path.basename(args.save_lambda_log)
                    )[0]
                    log_filepath = (
                        f"{log_dir or chr(46)}/"
                        f"{base_log_name}_user{user_id}.json"
                    )

                args_dict_snapshot = _build_log_args_dict(args)

                def log_callback(entries, draft_fwd, verify_fwd,
                                 _filepath=log_filepath,
                                 _args_dict=args_dict_snapshot):
                    if _filepath:
                        save_lambda_log(
                            entries, draft_fwd, verify_fwd, _filepath[:-5] + f"_q{query_index}.json", _args_dict
                        )

                generator = RelaxedSpeculativeGenerator(
                    target_model=target_model,
                    draft_model=user_model,
                    tokenizer=tokenizer,
                    mlp_classifier=mlp_classifier,
                    temp=args.temperature,
                    top_p=args.target_top_p,
                    target_temp=args.target_temperature,
                    use_cache=not args.no_cache,
                    lambda_max=args.lambda_max,
                    lambda_min=args.lambda_min,
                    static_lambda=args.static_lambda,
                    mlp_layer_idx=args.mlp_layer_idx,
                    save_log_callback=log_callback if args.save_lambda_log else None,
                    entropy_gate_gamma=args.entropy_gate_gamma,
                    entropy_gate_beta=args.entropy_gate_beta,
                    entropy_gate_warmup=args.entropy_gate_warmup,
                    no_entropy_gate=args.no_entropy_gate,
                )

            user_data = test_data[user_id]
            user_profile = None
            if args.add_profile and profile_data and user_id < len(profile_data):
                user_profile = profile_data[user_id]["output"]

            bm25_model = None
            history_list = None
            if args.k > 0 and len(user_data.get("profile", [])) > 0:
                bm25_model, history_list = build_history_index(
                    user_data["profile"], args.task_name, prompt_template
                )

            queries = user_data.get("query", [])[: args.max_queries_per_user]
            for query_index, query in enumerate(queries):
                prompt = build_prompt(
                    query_input=query["input"],
                    task_name=args.task_name,
                    prompt_template=prompt_template,
                    k=args.k,
                    user_profile=user_profile,
                    bm25_model=bm25_model,
                    history_list_data=history_list,
                    add_profile=args.add_profile,
                )

                if args.benchmark:
                    with torch.random.fork_rng():
                        for seed in (-1,0,1,2,3,4):
                            torch.manual_seed(max(0, seed))
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            _, measurements = generator.generate(prompt, args.max_new_tokens, args.lookahead_k)
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            elapsed = time.perf_counter()-t0
                            if seed >= 0:
                                benchmark.append(dict(user=user_id, query=query_index, seed=seed,
                                    ms_per_token=1000*elapsed/max(1,measurements["total_generated_tokens"])))
                if args.measure_latency and torch.cuda.is_available():
                    torch.cuda.synchronize()
                start_time = time.perf_counter()

                if args.use_speculative:
                    output, gen_stats = generator.generate(
                        prompt,
                        max_new_tokens=args.max_new_tokens,
                        lookahead_k=args.lookahead_k,
                    )
                    if args.estimate_flops:
                        flops_stats.add_speculative(gen_stats)
                elif args.use_baseline_only:
                    output = standard_generate(
                        user_model, tokenizer, prompt,
                        args.max_new_tokens,
                        args.repetition_penalty,
                        args.temperature,
                    )
                    if args.estimate_flops:
                        approx_tokens = len(tokenizer.encode(output))
                        flops_stats.add_baseline_tokens(approx_tokens)
                else:
                    output = cope_generate(
                        base_model, user_model, tokenizer, prompt,
                        args.alpha, args.tau,
                        args.max_new_tokens,
                        args.repetition_penalty,
                        args.debug,
                    )

                if args.measure_latency and torch.cuda.is_available():
                    torch.cuda.synchronize()
                latency_sec = time.perf_counter() - start_time
                output_tokens = gen_stats["total_generated_tokens"] if args.use_speculative else len(tokenizer.encode(output, add_special_tokens=False))

                if args.measure_latency:
                    latency_stats.add(
                        query_id=query.get("id", f"{user_id}_{len(all_predictions)}"),
                        user_id=user_id,
                        latency_sec=latency_sec,
                        output_tokens=output_tokens,
                    )

                all_predictions.append(
                    {
                        "id": query.get("id", f"{user_id}_{len(all_predictions)}"),
                        "output": output,
                        "user_id": user_id,
                    }
                )

            successful_users.append(user_id)
            del user_model
            if generator is not None:
                del generator
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:  # pragma: no cover - per-user resilience
            print(f"\n[error] user {user_id}: {e}")
            traceback.print_exc()
            failed_users.append(user_id)

    # ---- 8) Reporting ----
    if args.measure_latency:
        print_latency_report(latency_stats)

    flops_report = None
    if args.estimate_flops and args.use_speculative:
        # Approximate parameter counts for the FLOPs estimate.
        DRAFT_PARAMS = 4e9
        TARGET_PARAMS = 30e9
        flops_report = flops_stats.estimate(DRAFT_PARAMS, TARGET_PARAMS)
        print_flops_report(flops_report)

    # ---- 9) Save results ----
    output_dir = "./output/OPPU"
    os.makedirs(output_dir, exist_ok=True)
    output_filename = _build_output_filename(args, output_dir)

    output_json: Dict[str, Any] = {
        "task": name2taskid.get(args.task_name, args.task_name),
        "task_name": args.task_name,
        "task_lora": args.task_lora if not args.no_user_lora else None,
        "model": (
            f"{describe_run_mode(args).split()[0]}_{os.path.basename(args.model_name)}"
        ),
        "use_speculative": args.use_speculative,
        "use_baseline_only": args.use_baseline_only,
        "alpha": (
            args.alpha
            if not args.use_baseline_only and not args.use_speculative
            else None
        ),
        "tau": (
            args.tau
            if not args.use_baseline_only and not args.use_speculative
            else None
        ),
        "lookahead_k": args.lookahead_k if args.use_speculative else None,
        "lambda_max": args.lambda_max if args.use_speculative else None,
        "lambda_min": args.lambda_min if args.use_speculative else None,
        "static_lambda": args.static_lambda if args.use_speculative else None,
        "confidence_threshold": (
            args.confidence_threshold if args.use_speculative else None
        ),
        "entropy_gate_gamma": (
            args.entropy_gate_gamma if args.use_speculative else None
        ),
        "entropy_gate_beta": (
            args.entropy_gate_beta if args.use_speculative else None
        ),
        "entropy_gate_warmup": (
            args.entropy_gate_warmup if args.use_speculative else None
        ),
        "no_entropy_gate": (
            args.no_entropy_gate if args.use_speculative else None
        ),
        "mlp_classifier_path": (
            args.mlp_classifier_path
            if args.use_speculative and not args.static_lambda
            else None
        ),
        "target_model_path": (
            args.target_model_path if args.use_speculative else None
        ),
        "no_logic_gate": args.no_logic_gate,
        "no_user_lora": args.no_user_lora,
        "mlp_layer_idx": args.mlp_layer_idx if args.use_speculative else None,
        "k": args.k,
        "add_profile": args.add_profile,
        "use_dpo_model": args.use_dpo_model,
        "temperature": args.temperature,
        "seed": args.seed,
        "projection_seed": args.projection_seed,
        "target_temperature": args.target_temperature,
        "target_top_p": args.target_top_p,
        "repetition_penalty": args.repetition_penalty,
        "golds": all_predictions,
        "statistics": {
            "successful_users": len(successful_users),
            "failed_users": failed_users,
            "total_predictions": len(all_predictions),
        },
    }

    if args.measure_latency:
        summary = latency_stats.summary()
        output_json["latency_stats"] = {
            "per_query": latency_stats.records,
            "avg_latency_sec": (
                float(summary["avg_latency_sec"])
                if summary["avg_latency_sec"] is not None
                else None
            ),
            "avg_ms_per_token": (
                float(summary["avg_ms_per_token"])
                if summary["avg_ms_per_token"] is not None
                else None
            ),
        }

    if benchmark:
        output_json["benchmark"] = {"runs":benchmark, "mean_ms_per_token":float(np.mean([r["ms_per_token"] for r in benchmark]))}
    if flops_report is not None:
        output_json["flops_estimation"] = flops_report

    import json
    with open(output_filename, "w") as f:
        json.dump(output_json, f, indent=4)

    print(f"\n[done] Results saved to: {output_filename}")
    if failed_users or not all_predictions:
        raise SystemExit("Incomplete inference. Inspect the user records before evaluation.")


if __name__ == "__main__":
    main()
