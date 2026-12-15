"""Inference options for PSD and baselines."""
from __future__ import annotations

import argparse
import warnings


TASK_CHOICES = (
    "citation",
    "movie_tagging",
    "news_categorize",
    "news_headline",
    "product_rating",
    "scholarly_title",
    "tweet_paraphrase",
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the full PSD CLI parser."""
    parser = argparse.ArgumentParser(
        description="CoPE / OPPU inference with Personalised Speculative Decoding (PSD)."
    )

    # ---- Model and task ----
    parser.add_argument("--model_name", type=str,
                        default="./models/Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--task_name", type=str, required=True,
                        choices=TASK_CHOICES)
    parser.add_argument("--k", type=int, default=0,
                        help="Number of BM25-retrieved history items to prepend.")
    parser.add_argument("--task_lora_dir", type=str, default="./ckpt")
    parser.add_argument("--oppu_lora_dir", type=str, default="./ckpt")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="CoPE contrastive strength.")
    parser.add_argument("--tau", type=float, default=0.1,
                        help="CoPE plausibility threshold.")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--target_temperature", type=float, default=0.7)
    parser.add_argument("--target_top_p", type=float, default=0.95)
    parser.add_argument("--projection_seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--task_lora", default=None)
    parser.add_argument("--start_user", type=int, default=0)
    parser.add_argument("--end_user", type=int, default=None)
    parser.add_argument("--add_profile", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--use_dpo_model", action="store_true")

    # ---- Decoding modes ----
    parser.add_argument("--use_baseline_only", action="store_true",
                        help="Use OPPU baseline only (no contrastive decoding).")
    parser.add_argument("--use_speculative", action="store_true",
                        help="Use personalised speculative decoding (PSD).")

    # ---- Speculative decoding ----
    parser.add_argument("--lookahead_k", type=int, default=3,
                        help="Number of draft tokens generated per step.")
    parser.add_argument(
        "--target_model_path", type=str,
        default="./models/Qwen/Qwen3-30B-A3B-Instruct-2507",
        help="Path to the large target model used as verifier.",
    )
    parser.add_argument(
        "--mlp_classifier_path", type=str,
        default="./router.pt",
        help="Path to the MLP classifier used for dynamic lambda routing.",
    )

    parser.add_argument("--lambda_max", type=float, default=1.0)
    parser.add_argument("--lambda_min", type=float, default=0.2)
    parser.set_defaults(confidence_threshold=1.0)
    # ---- Ablation toggles ----
    parser.add_argument("--static_lambda", action="store_true",
                        help="Disable MLP routing; use a single static lambda.")
    parser.add_argument("--lambda_value", type=float, default=None,
                        help="Single lambda for static mode.  When set together "
                             "with --static_lambda it overrides lambda_max and "
                             "lambda_min.")
    parser.add_argument("--no_logic_gate", action="store_true", help="Disable entropy gating.")
    parser.add_argument("--no_user_lora", action="store_true",
                        help="Disable user-specific LoRA: use the base model "
                             "as draft.")
    parser.add_argument("--mlp_layer_idx", type=int, default=-1,
                        help="Which target hidden layer feeds the MLP "
                             "(-1 = last layer).")
    parser.add_argument("--save_lambda_log", type=str, default=None,
                        help="If provided, save token-level lambda/entropy/"
                             "acceptance logs (JSON) to this file.")
    parser.add_argument("--benchmark", action="store_true", help="Warm up and measure five PSD runs per query.")
    parser.add_argument("--measure_latency", action="store_true",
                        help="Measure per-query generation latency.")
    parser.add_argument("--estimate_flops", action="store_true",
                        help="Estimate FLOPs for PSD vs target-only baseline.")

    # ---- Entropy-spike logic gate (Algorithm S1) ----
    parser.add_argument("--entropy_gate_gamma", type=float, default=2.0,
                        help="Sensitivity gamma for the entropy-spike logic gate.  "
                             "Token is vetoed if H_k > H_bar_{k-1} + gamma*sigma_H.  "
                             "Higher = more permissive.")
    parser.add_argument("--entropy_gate_beta", type=float, default=0.9,
                        help="EMA decay for the running entropy mean H_bar_k.")
    parser.add_argument("--entropy_gate_warmup", type=int, default=16,
                        help="Number of initial tokens during which the gate is "
                             "kept inactive.")
    parser.add_argument("--no_entropy_gate", action="store_true",
                        help="Disable the entropy-spike logic gate.")

    # ---- Backwards-compatibility aliases (deprecated) ----
    parser.add_argument("--gamma_personal", type=float, default=None,
                        help="[DEPRECATED] alias for --lambda_max")
    parser.add_argument("--gamma_factual", type=float, default=None,
                        help="[DEPRECATED] alias for --lambda_min")
    parser.add_argument("--static_gamma", action="store_true",
                        help="[DEPRECATED] alias for --static_lambda")
    parser.add_argument("--gamma", type=float, default=None,
                        help="[DEPRECATED] alias for --lambda_value")
    parser.add_argument("--save_gamma_log", type=str, default=None,
                        help="[DEPRECATED] alias for --save_lambda_log")

    # ---- Misc ----
    parser.add_argument("--max_queries_per_user", type=int, default=None,
                        help="Maximum number of queries to process per user.")

    return parser


def resolve_deprecated_aliases(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve option names and static relaxation settings."""
    if args.gamma_personal is not None:
        warnings.warn(
            "--gamma_personal is deprecated; use --lambda_max instead.",
            DeprecationWarning, stacklevel=2,
        )
        args.lambda_max = args.gamma_personal
    if args.gamma_factual is not None:
        warnings.warn(
            "--gamma_factual is deprecated; use --lambda_min instead.",
            DeprecationWarning, stacklevel=2,
        )
        args.lambda_min = args.gamma_factual
    if args.static_gamma:
        warnings.warn(
            "--static_gamma is deprecated; use --static_lambda instead.",
            DeprecationWarning, stacklevel=2,
        )
        args.static_lambda = True
    if args.gamma is not None:
        warnings.warn(
            "--gamma is deprecated; use --lambda_value instead.",
            DeprecationWarning, stacklevel=2,
        )
        args.lambda_value = args.gamma
    if args.save_gamma_log is not None:
        warnings.warn(
            "--save_gamma_log is deprecated; use --save_lambda_log instead.",
            DeprecationWarning, stacklevel=2,
        )
        args.save_lambda_log = args.save_gamma_log

    if args.static_lambda:
        args.lambda_max = args.lambda_min = 0.6 if args.lambda_value is None else args.lambda_value
    elif args.lambda_value is not None:
        raise ValueError("--lambda_value requires --static_lambda")
    if args.no_logic_gate:
        args.no_entropy_gate = True
    return args


def describe_run_mode(args: argparse.Namespace) -> str:
    """Return a short human-readable description of the active run mode."""
    if args.use_speculative:
        run_mode = (
            "Speculative (Static Lambda)"
            if args.static_lambda
            else "Speculative (Dynamic Lambda)"
        )
        if args.no_entropy_gate:
            run_mode += " [No Entropy Gate]"
        if args.no_user_lora:
            run_mode += " [No User LoRA]"
        return run_mode
    if args.use_baseline_only:
        return "OPPU_Baseline"
    return "CoPE"


def print_run_banner(args: argparse.Namespace) -> None:
    """Pretty-print the active configuration."""
    run_mode = describe_run_mode(args)
    print("=" * 60)
    print(f"{run_mode} Inference")
    print("=" * 60)
    print(f"Task: {args.task_name}")
    print(f"Users: {args.start_user} to "
          f"{'all' if args.end_user is None else args.end_user}")
    print(f"k: {args.k}")
    if args.use_speculative:
        print("Speculative Decoding Parameters:")
        print(f"  Lookahead K:    {args.lookahead_k}")
        print(f"  Target Model:   {args.target_model_path}")
        draft_kind = "Base" if args.no_user_lora else "User-specific LoRA"
        print(f"  Draft Model:    {draft_kind}")
        if args.static_lambda:
            print(f"  Static Lambda:  {args.lambda_max} (MLP disabled)")
        else:
            print(f"  Dynamic Lambda: max={args.lambda_max} (personalised), "
                  f"min={args.lambda_min} (factual)")
        gate_note = " [DISABLED]" if args.no_entropy_gate else ""
        print(f"  Entropy Gate:   gamma={args.entropy_gate_gamma}, "
              f"beta={args.entropy_gate_beta}{gate_note}")
        layer_note = (
            "last layer" if args.mlp_layer_idx == -1
            else f"layer {args.mlp_layer_idx}"
        )
        print(f"  MLP Layer Idx:  {args.mlp_layer_idx} ({layer_note})")
        if args.save_lambda_log:
            print(f"  Lambda/entropy log -> {args.save_lambda_log}")
        if args.measure_latency:
            print("  Latency measurement enabled")
        if args.estimate_flops:
            print("  FLOPs estimation enabled")
    elif not args.use_baseline_only:
        print(f"Alpha: {args.alpha}, Tau: {args.tau}")
    print(f"Add Profile:    {args.add_profile}")
    print(f"DPO Model:      {args.use_dpo_model}")
    print(f"Temperature:    {args.temperature}")
    print("=" * 60)
