"""
Logging, statistics and result-serialisation helpers.

Three pieces of bookkeeping are factored out of the inference loop:

* token-level lambda / entropy / acceptance traces (per query),
* per-query latency measurements,
* coarse FLOPs accounting comparing PSD against a target-only baseline.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ----------------------------------------------------------------------
# Token-level log file
# ----------------------------------------------------------------------
def save_lambda_log(
    log_entries: List[Dict[str, Any]],
    draft_fwd: int,
    verify_fwd: int,
    filepath: str,
    args_dict: Dict[str, Any],
) -> None:
    """Persist a token-level trace for one user/query group as JSON.

    Parameters
    ----------
    log_entries : list of dict
        One dict per generated token, as produced by
        :class:`psd.generator.RelaxedSpeculativeGenerator`.
    draft_fwd, verify_fwd : int
        Forward-pass counts for FLOPs accounting.
    filepath : str
        Output path; parent directories are created if missing.
    args_dict : dict
        A snapshot of the relevant CLI arguments, embedded into the log
        for reproducibility.
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    payload = {
        "log_entries": log_entries,
        "draft_forward_count": draft_fwd,
        "verify_forward_count": verify_fwd,
        "args": args_dict,
    }
    with open(filepath, "w") as f:
        json.dump(payload, f, indent=2)


# ----------------------------------------------------------------------
# Latency / FLOPs accumulators
# ----------------------------------------------------------------------
@dataclass
class LatencyStats:
    """Accumulator for per-query latency measurements."""

    records: List[Dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        query_id: Any,
        user_id: int,
        latency_sec: float,
        output_tokens: int,
    ) -> None:
        ms_per_token = (latency_sec * 1000) / output_tokens if output_tokens > 0 else 0.0
        self.records.append(
            {
                "query_id": query_id,
                "user_id": user_id,
                "latency_sec": latency_sec,
                "output_tokens": output_tokens,
                "ms_per_token": ms_per_token,
            }
        )

    def summary(self) -> Dict[str, Optional[float]]:
        if not self.records:
            return {"avg_latency_sec": None, "avg_ms_per_token": None}
        n = len(self.records)
        return {
            "avg_latency_sec": sum(r["latency_sec"] for r in self.records) / n,
            "avg_ms_per_token": sum(r["ms_per_token"] for r in self.records) / n,
        }


@dataclass
class FlopsStats:
    """Counters for forward-pass-based FLOPs accounting."""

    draft_forwards: int = 0
    verify_forwards: int = 0
    total_tokens: int = 0

    def add_speculative(self, gen_stats: Dict[str, int]) -> None:
        self.draft_forwards += gen_stats["draft_forward_count"]
        self.verify_forwards += gen_stats["verify_forward_count"]
        self.total_tokens += gen_stats["total_generated_tokens"]

    def add_baseline_tokens(self, n_tokens: int) -> None:
        self.draft_forwards += n_tokens

    def estimate(
        self, draft_params: float, target_params: float
    ) -> Dict[str, float]:
        """Compute coarse FLOPs estimates and the speedup ratio.

        FLOPs are approximated as ``2 * params * forwards``, which is
        accurate enough for relative comparisons between configurations.
        """
        draft_flops = 2 * draft_params * self.draft_forwards
        target_flops = 2 * target_params * self.verify_forwards
        total_flops = draft_flops + target_flops
        baseline_flops = 2 * target_params * self.total_tokens
        speedup_ratio = baseline_flops / total_flops if total_flops > 0 else 0.0
        return {
            "draft_forwards": self.draft_forwards,
            "verify_forwards": self.verify_forwards,
            "total_tokens": self.total_tokens,
            "draft_flops": draft_flops,
            "target_flops": target_flops,
            "total_psd_flops": total_flops,
            "baseline_flops": baseline_flops,
            "speedup_ratio": speedup_ratio,
        }


# ----------------------------------------------------------------------
# Console reporting
# ----------------------------------------------------------------------
def print_latency_report(stats: LatencyStats) -> None:
    if not stats.records:
        return
    summary = stats.summary()
    print("\n" + "=" * 60)
    print("Latency Statistics:")
    print(f"  Average latency per query: {summary['avg_latency_sec']:.2f} sec")
    print(f"  Average ms per token:      {summary['avg_ms_per_token']:.2f} ms/token")
    print("=" * 60)


def print_flops_report(stats: Dict[str, float]) -> None:
    print("\n" + "=" * 60)
    print("FLOPs Estimation (Speculative Decoding):")
    print(f"  Draft model forwards:   {stats['draft_forwards']}")
    print(f"  Verify model forwards:  {stats['verify_forwards']}")
    print(f"  Total generated tokens: {stats['total_tokens']}")
    print(f"  Draft FLOPs:            {stats['draft_flops']:.2e}")
    print(f"  Target FLOPs:           {stats['target_flops']:.2e}")
    print(f"  Total PSD FLOPs:        {stats['total_psd_flops']:.2e}")
    print(f"  Baseline (target only): {stats['baseline_flops']:.2e}")
    print(f"  Speedup ratio (FLOPs):  {stats['speedup_ratio']:.2f}x (higher is better)")
    print("=" * 60)
