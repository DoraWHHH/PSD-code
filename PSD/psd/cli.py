"""
Command-line interface for the PSD inference script.

The argument parser is factored out so that downstream code (tests,
notebooks, alternative entry points) can build an ``argparse.Namespace``
programmatically without copy-pasting.

Naming reference (matches the paper after the refactor)
-------------------------------------------------------
``lambda``                 = relaxation coefficient (paper Eq. 5-6)
    ``lambda_max``         = personalised end of the range (default 10.0)
    ``lambda_min``         = factual end of the range     (default  2.0)
    ``static_lambda``      = use a single value for every position

``gamma``                  = entropy-gate sensitivity (paper Eq. 9)
    ``entropy_gate_gamma`` = threshold multiplier (default 2.0)
    ``entropy_gate_beta``  = EMA decay (default 0.9)
    ``entropy_gate_warmup``= tokens skipped before the gate activates

Old CLI flags (``--gamma_personal`` / ``--gamma_factual`` /
``--static_gamma`` / ``--gamma`` / ``--save_gamma_log``) are still
accepted as deprecated aliases and emit a ``DeprecationWarning`` at
runtime; remove them once your launch scripts have been updated.
"""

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
    parser.add_argument("--alpha", type=float, default=0.3,
                        help="CoPE contrastive strength.")
    parser.add_argument("--tau", type=float, default=0.1,
                        help="CoPE plausibility threshold.")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--temperature", type=float, default=0.1)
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
    parser.add_argument("--lookahead_k", type=int, default=4,
                        help="Number of draft tokens generated per step.")
    parser.add_argument(
        "--target_model_path", type=str,
        default="/fs/fast/u2022201286/Plain_main/models/Qwen/Qwen3-30B-A3B-Instruct-2507",
        help="Path to the large target model used as verifier.",
    )
    parser.add_argument(
        "--mlp_classifier_path", type=str,
        default="/fs/fast/u2022201286/Plain_main/ht_score_QWEN/mlp_classifier_fact_persona.pth",
        help="Path to the MLP classifier used for dynamic lambda routing.",
    )

    # ---- Relaxation lambdas (paper Eq. 5-6) ----
    parser.add_argument("--lambda_max", type=float, default=10.0,
                        help="Lambda for personalised tokens (MLP class 1).  "
                             "Higher values trust the draft model more.")
    parser.add_argument("--lambda_min", type=float, default=2.0,
                        help="Lambda for factual tokens (MLP class 0).  "
                             "Lower values mean stricter verification.")

    # ---- Confidence-threshold fast-path ----
    parser.add_argument("--confidence_threshold", type=float, default=1.0,
                        help="If draft probability exceeds this threshold, the "
                             "token is accepted directly without verification.  "
                             "Default 1.0 disables the fast-path.")

    # ---- Ablation toggles ----
    parser.add_argument("--static_lambda", action="store_true",
                        help="Disable MLP routing; use a single static lambda.")
    parser.add_argument("--lambda_value", type=float, default=None,
                        help="Single lambda for static mode.  When set together "
                             "with --static_lambda it overrides lambda_max and "
                             "lambda_min.")
    parser.add_argument("--no_logic_gate", action="store_true",
                        help="Disable the confidence-threshold fast-path "
                             "(equivalent to confidence_threshold=1.0).")
    parser.add_argument("--no_user_lora", action="store_true",
                        help="Disable user-specific LoRA: use the base model "
                             "(with task LoRA) as draft.")
    parser.add_argument("--mlp_layer_idx", type=int, default=-1,
                        help="Which target hidden layer feeds the MLP "
                             "(-1 = last layer).")
    parser.add_argument("--save_lambda_log", type=str, default=None,
                        help="If provided, save token-level lambda/entropy/"
                             "acceptance logs (JSON) to this file.")
    parser.add_argument("--measure_latency", action="store_true",
                        help="Measure per-query generation latency.")
    parser.add_argument("--estimate_flops", action="store_true",
                        help="Estimate FLOPs for PSD vs target-only baseline.")

    # ---- Entropy-spike logic gate (paper Eq. 8-9) ----
    parser.add_argument("--entropy_gate_gamma", type=float, default=2.0,
                        help="Sensitivity gamma for the entropy-spike logic gate.  "
                             "Token is vetoed if H_k > H_bar_{k-1} + gamma*sigma_H.  "
                             "Higher = more permissive.")
    parser.add_argument("--entropy_gate_beta", type=float, default=0.9,
                        help="EMA decay for the running entropy mean H_bar_k.")
    parser.add_argument("--entropy_gate_warmup", type=int, default=4,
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
    parser.add_argument("--max_queries_per_user", type=int, default=2,
                        help="Maximum number of queries to process per user.")

    return parser


def resolve_deprecated_aliases(args: argparse.Namespace) -> argparse.Namespace:
    """Translate deprecated aliases into their canonical names.

    Each deprecated flag emits a ``DeprecationWarning`` so launch scripts
    can be updated incrementally.  The function also collapses the
    static-lambda mode (where ``lambda_max`` and ``lambda_min`` share a
    single value) and applies ``--no_logic_gate`` to the confidence
    threshold.
    """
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

    # Static-lambda mode: collapse the two lambdas into one.
    if args.static_lambda and args.lambda_value is not None:
        args.lambda_max = args.lambda_value
        args.lambda_min = args.lambda_value

    # --no_logic_gate sets the confidence-threshold fast-path to off.
    if args.no_logic_gate:
        args.confidence_threshold = 1.0

    return args


def describe_run_mode(args: argparse.Namespace) -> str:
    """Return a short human-readable description of the active run mode."""
    if args.use_speculative:
        run_mode = (
            "Speculative (Static Lambda)"
            if args.static_lambda
            else "Speculative (Dynamic Lambda)"
        )
        if args.no_logic_gate:
            run_mode += " [No Confidence Fast-Path]"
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
    print(f"{run_mode} Inference with Qwen3-4B")
    print("=" * 60)
    print(f"Task: {args.task_name}")
    print(f"Users: {args.start_user} to "
          f"{'all' if args.end_user is None else args.end_user}")
    print(f"k: {args.k}")
    if args.use_speculative:
        print("Speculative Decoding Parameters:")
        print(f"  Lookahead K:    {args.lookahead_k}")
        print(f"  Target Model:   {args.target_model_path}")
        draft_kind = "Base (task LoRA)" if args.no_user_lora else "User-specific LoRA (Qwen3-4B)"
        print(f"  Draft Model:    {draft_kind}")
        if args.static_lambda:
            print(f"  Static Lambda:  {args.lambda_max} (MLP disabled)")
        else:
            print(f"  Dynamic Lambda: max={args.lambda_max} (personalised), "
                  f"min={args.lambda_min} (factual)")
        print(f"  Confidence Threshold: {args.confidence_threshold} (fast-path)")
        if args.no_logic_gate:
            print("    -> Confidence fast-path disabled "
                  "(all tokens go to verification)")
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
