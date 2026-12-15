"""
Personalised Speculative Decoding (PSD) generator.

Implements the dual-gated relaxed speculative decoding algorithm:

    Gate (1) Distributional gate:
        Relaxed acceptance with a per-token coefficient ``lambda``.
        See paper Eq. (6) and Eq. (14).

    Gate (2) Logic-preserving entropy gate:
        Veto a draft token whose target-model entropy ``H_k`` deviates
        sharply from the running mean, indicating a logical pivot.
        See paper Eq. (8)-(10).

The two gates are composed multiplicatively: a token is finally
accepted only if Gate (1) accepts it AND Gate (2) does not fire.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class RelaxedSpeculativeGenerator:
    """Dual-gated relaxed speculative decoding generator.

    Parameters
    ----------
    target_model, draft_model : transformers.PreTrainedModel
        Verifier ("target") and drafter ("draft") language models.
        The draft model is typically the personalised LoRA model and
        the target model is the larger base verifier.
    tokenizer : transformers.PreTrainedTokenizer
    mlp_classifier : nn.Module or None
        The factual / personalised router.  Ignored when
        ``static_lambda`` is True.
    temp, top_p, top_k, repetition_penalty :
        Standard sampling-distribution hyperparameters.
    lambda_max, lambda_min : float
        Per-token relaxation coefficients (paper Eq. 6).
        ``lambda_max`` is used for personalised tokens (MLP class 1),
        ``lambda_min`` for factual tokens (MLP class 0).
    confidence_threshold : float
        Confidence-threshold fast-path: if the draft probability of
        a token exceeds this value, accept it directly without going
        through the verifier.  Setting this to ``1.0`` disables the
        fast-path.
    static_lambda : bool
        When True, every token uses ``lambda_max`` and the MLP router
        is not consulted (ablation switch).
    mlp_layer_idx : int
        Which target-model hidden layer feeds the MLP.  ``-1`` selects
        the last layer.
    save_log_callback : callable or None
        If provided, called with ``(log_entries, draft_fwd, verify_fwd)``
        at the end of each ``generate`` call.
    entropy_gate_gamma : float
        Sensitivity of the entropy-spike logic gate (paper Eq. 9).
    entropy_gate_beta : float
        EMA decay used to track ``H_bar_k`` and its variance.
    entropy_gate_warmup : int
        Number of initial tokens during which the gate is kept inactive
        so the running statistics can stabilise.
    no_entropy_gate : bool
        Disable Gate (2) entirely (ablation switch).
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        mlp_classifier,
        temp: float,
        top_p: float = 0.9,
        top_k: int = 10,
        repetition_penalty: float = 1.0,
        # ----- relaxation lambdas -----
        lambda_max: float = 10.0,
        lambda_min: float = 2.0,
        confidence_threshold: float = 1.0,
        static_lambda: bool = False,
        mlp_layer_idx: int = -1,
        save_log_callback: Optional[Callable[[List[Dict[str, Any]], int, int], None]] = None,
        # ----- entropy-gate parameters -----
        entropy_gate_gamma: float = 2.0,
        entropy_gate_beta: float = 0.9,
        entropy_gate_warmup: int = 4,
        no_entropy_gate: bool = False,
    ) -> None:
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.mlp_classifier = mlp_classifier
        self.temp = temp
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty

        # Relaxation coefficients (paper lambda).
        self.lambda_max = lambda_max
        self.lambda_min = lambda_min
        self.confidence_threshold = confidence_threshold
        self.static_lambda = static_lambda
        self.mlp_layer_idx = mlp_layer_idx
        self.save_log_callback = save_log_callback

        # Entropy-spike logic gate (paper gamma).
        self.entropy_gate_gamma = entropy_gate_gamma
        self.entropy_gate_beta = entropy_gate_beta
        self.entropy_gate_warmup = entropy_gate_warmup
        self.no_entropy_gate = no_entropy_gate
        self._H_bar: Optional[float] = None     # EMA mean of H_k
        self._H_var: Optional[float] = None     # EMA variance of H_k
        self._H_count: int = 0                  # tokens observed in current generation

        # MLP dtype for hidden-state cast.
        if not self.static_lambda and self.mlp_classifier is not None:
            self.mlp_dtype = next(mlp_classifier.parameters()).dtype
        else:
            self.mlp_dtype = torch.bfloat16

    # ------------------------------------------------------------------
    # Distribution helpers
    # ------------------------------------------------------------------
    def get_distribution(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Convert logits to a sampling distribution.

        Applies temperature scaling, repetition penalty (when
        ``input_ids`` is provided), top-k truncation and nucleus (top-p)
        truncation, and finally a softmax.
        """
        logits = logits / self.temp

        if self.repetition_penalty != 1.0 and input_ids is not None:
            for token_id in set(input_ids.squeeze(0).tolist()):
                logits[0, token_id] /= self.repetition_penalty

        if self.top_k > 0:
            top_k_values, _ = torch.topk(logits, self.top_k, dim=-1)
            min_top_k = top_k_values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_top_k, float("-inf"), logits)

        if self.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > self.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

        return F.softmax(logits, dim=-1)

    def get_dynamic_lambda(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the per-token relaxation coefficient ``lambda``.

        Implements paper Eq. (14):

            lambda(k) = lambda_max if MLP(h_k) == 1 else lambda_min

        In static-lambda mode the MLP is bypassed and ``lambda_max`` is
        returned for every token.

        Returns
        -------
        lam : torch.Tensor
            The relaxation coefficient.
        predictions : torch.Tensor
            The MLP class index (``0`` factual, ``1`` personalised).
            A dummy ``0`` is returned in static mode.
        """
        if self.static_lambda:
            lam = torch.tensor(
                self.lambda_max,
                device=self.target_model.device,
                dtype=torch.float32,
            )
            predictions = torch.tensor(0, device=self.target_model.device)
            return lam, predictions

        if hidden_states.dtype != self.mlp_dtype:
            hidden_states = hidden_states.to(self.mlp_dtype)

        with torch.no_grad():
            logits = self.mlp_classifier(hidden_states)
            predictions = logits.argmax(dim=-1)  # 0: factual, 1: personalised

        if predictions.dim() == 1:
            lam = self.lambda_max if predictions.item() == 1 else self.lambda_min
        else:
            lam = torch.where(predictions == 1, self.lambda_max, self.lambda_min)
        return lam, predictions

    @staticmethod
    def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
        """Shannon entropy ``H = -sum p log p`` of a logit distribution."""
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        return -torch.sum(probs * log_probs, dim=-1)

    # ------------------------------------------------------------------
    # Entropy-gate machinery (paper Eq. 8-9)
    # ------------------------------------------------------------------
    def _reset_entropy_state(self) -> None:
        """Reset per-sequence EMA statistics; called at the start of generate()."""
        self._H_bar = None
        self._H_var = None
        self._H_count = 0

    def entropy_gate_violates(self, target_logits_at_k: torch.Tensor) -> bool:
        """Apply paper Eq. (9) to decide whether to veto a token.

            1_logic(k) = 1[ H_k > H_bar_{k-1} + gamma * sigma_H ].

        The decision uses statistics from prior tokens (paper's
        ``H_bar_{k-1}`` indexing); the EMA is updated *after* the decision
        is made.  During the first ``entropy_gate_warmup`` tokens the gate
        never fires so the running statistics have time to stabilise.
        When ``no_entropy_gate`` is True the method always returns False.
        """
        if self.no_entropy_gate:
            return False

        H_k = float(self.compute_entropy(target_logits_at_k).item())

        if self._H_count < self.entropy_gate_warmup or self._H_bar is None:
            violates = False
        else:
            sigma_H = max(self._H_var, 0.0) ** 0.5
            threshold = self._H_bar + self.entropy_gate_gamma * sigma_H
            violates = H_k > threshold

        # EMA update of mean and variance.
        beta = self.entropy_gate_beta
        if self._H_bar is None:
            self._H_bar = H_k
            self._H_var = 0.0
        else:
            prev_mean = self._H_bar
            self._H_bar = beta * self._H_bar + (1.0 - beta) * H_k
            self._H_var = (
                beta * self._H_var + (1.0 - beta) * (H_k - prev_mean) ** 2
            )
        self._H_count += 1
        return violates

    # ------------------------------------------------------------------
    # Main generation loop
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        lookahead_k: int = 4,
    ) -> Tuple[str, Dict[str, int]]:
        """Generate a continuation of ``prompt`` under PSD.

        Returns
        -------
        generated_text : str
            The decoded continuation (without the prompt).
        stats : dict
            Forward-pass counters and total generated-token count, used
            for FLOPs accounting.
        """
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(
            self.target_model.device
        )
        input_len = input_ids.shape[1]
        n_generated = 0

        # Reset per-sequence entropy-gate statistics.
        self._reset_entropy_state()

        log_entries: List[Dict[str, Any]] = []
        draft_forward_count = 0
        verify_forward_count = 0

        while n_generated < max_new_tokens:
            draft_tokens: List[torch.Tensor] = []
            draft_probs: List[torch.Tensor] = []
            draft_entropies: List[Optional[float]] = []
            curr_inputs = input_ids

            # ---- 1) Draft phase ----
            for _ in range(lookahead_k):
                if n_generated >= max_new_tokens:
                    break

                with torch.no_grad():
                    outputs = self.draft_model(curr_inputs)
                    next_token_logits = outputs.logits[:, -1, :]
                    probs = self.get_distribution(next_token_logits, curr_inputs)
                    next_token = torch.multinomial(probs, num_samples=1)
                    token_prob = probs.gather(1, next_token)
                    draft_forward_count += 1

                entropy: Optional[float]
                if self.save_log_callback is not None:
                    entropy = float(self.compute_entropy(next_token_logits).item())
                else:
                    entropy = None

                # Confidence-threshold fast-path.
                if token_prob.item() > self.confidence_threshold:
                    input_ids = torch.cat([input_ids, next_token], dim=1)
                    n_generated += 1
                    curr_inputs = input_ids
                    if self.save_log_callback is not None:
                        log_entries.append(
                            {
                                "step": n_generated,
                                "token_id": next_token.item(),
                                "token_text": self.tokenizer.decode(next_token[0]),
                                "draft_prob": token_prob.item(),
                                "accepted": "high_confidence_direct",
                                "entropy": entropy,
                                "lambda": None,
                                "prediction": None,
                                "accept_ratio": None,
                            }
                        )
                else:
                    draft_tokens.append(next_token)
                    draft_probs.append(token_prob)
                    draft_entropies.append(entropy)
                    curr_inputs = torch.cat([curr_inputs, next_token], dim=1)

            if len(draft_tokens) == 0:
                continue

            # ---- 2) Verify phase ----
            with torch.no_grad():
                target_outputs = self.target_model(
                    curr_inputs, output_hidden_states=True
                )
                target_logits = target_outputs.logits
                if self.mlp_layer_idx == -1:
                    last_hidden_states = target_outputs.hidden_states[-1]
                else:
                    if self.mlp_layer_idx < len(target_outputs.hidden_states):
                        last_hidden_states = target_outputs.hidden_states[
                            self.mlp_layer_idx
                        ]
                    else:
                        last_hidden_states = target_outputs.hidden_states[-1]
                verify_forward_count += 1

            start_pos = input_ids.shape[1] - 1
            accepted_count = 0

            # ---- 3) Dual-gated accept / reject ----
            for i, draft_token in enumerate(draft_tokens):
                if n_generated >= max_new_tokens:
                    break

                # Distributional gate (1): relaxed acceptance with per-token lambda.
                p_dist = self.get_distribution(
                    target_logits[:, start_pos + i, :],
                    curr_inputs[:, : start_pos + i + 1],
                )
                p_val = p_dist.gather(1, draft_token)
                q_val = draft_probs[i]

                token_hidden = last_hidden_states[:, start_pos + i, :]
                lam, pred = self.get_dynamic_lambda(token_hidden)

                if not isinstance(lam, torch.Tensor):
                    lam = torch.tensor(lam, device=p_val.device, dtype=p_val.dtype)
                else:
                    lam = lam.to(p_val.device).to(p_val.dtype)

                # alpha = min(1, lambda * p_target / q_draft).
                #
                # Note: this is the implementation choice in the original
                # codebase; paper Eq. 6 writes
                #     alpha = min(1, lambda + (1 - lambda) * r),
                # where r = p_target / q_draft.  Replace the inner expression
                # below if you want the strict paper-Eq.6 formulation.
                alpha = torch.min(
                    torch.tensor(1.0, device=p_val.device, dtype=p_val.dtype),
                    (p_val * lam) / q_val,
                )

                noise = torch.rand(1, device=alpha.device, dtype=alpha.dtype)
                accepted_dist = noise < alpha  # gate (1)

                # Logic gate (2): entropy-spike check on target logits.
                # Paper Eq. (10): final accept = accepted_dist AND NOT 1_logic.
                if accepted_dist:
                    logic_violates = self.entropy_gate_violates(
                        target_logits[:, start_pos + i, :]
                    )
                else:
                    # Gate (2) is only consulted on dist-accepted tokens.
                    logic_violates = False

                accepted = bool(accepted_dist) and (not logic_violates)

                if accepted:
                    input_ids = torch.cat([input_ids, draft_token], dim=1)
                    n_generated += 1
                    accepted_count += 1
                    if self.save_log_callback is not None:
                        log_entries.append(
                            {
                                "step": n_generated,
                                "token_id": draft_token.item(),
                                "token_text": self.tokenizer.decode(draft_token[0]),
                                "draft_prob": q_val.item(),
                                "target_prob": p_val.item(),
                                "lambda": lam.item() if torch.is_tensor(lam) else lam,
                                "prediction": (
                                    pred.item() if torch.is_tensor(pred) else pred
                                ),
                                "accept_ratio": alpha.item(),
                                "accepted": True,
                                "logic_gate_fired": False,
                                "entropy": (
                                    draft_entropies[i] if i < len(draft_entropies) else None
                                ),
                                "H_bar": self._H_bar,
                            }
                        )
                else:
                    rejection_source = (
                        "logic_gate"
                        if (bool(accepted_dist) and logic_violates)
                        else "relaxed_alpha"
                    )
                    correct_token = torch.multinomial(p_dist, num_samples=1)
                    input_ids = torch.cat([input_ids, correct_token], dim=1)
                    n_generated += 1
                    if self.save_log_callback is not None:
                        log_entries.append(
                            {
                                "step": n_generated,
                                "token_id": correct_token.item(),
                                "token_text": self.tokenizer.decode(correct_token[0]),
                                "draft_prob": q_val.item(),
                                "target_prob": p_val.item(),
                                "lambda": lam.item() if torch.is_tensor(lam) else lam,
                                "prediction": (
                                    pred.item() if torch.is_tensor(pred) else pred
                                ),
                                "accept_ratio": alpha.item(),
                                "accepted": False,
                                "logic_gate_fired": (rejection_source == "logic_gate"),
                                "rejection_source": rejection_source,
                                "rejected_draft_token": draft_token.item(),
                                "entropy": (
                                    draft_entropies[i] if i < len(draft_entropies) else None
                                ),
                                "H_bar": self._H_bar,
                            }
                        )
                    break

            # ---- Bonus token (all drafts accepted) ----
            if accepted_count == len(draft_tokens):
                p_last = self.get_distribution(target_logits[:, -1, :], curr_inputs)
                extra_token = torch.multinomial(p_last, num_samples=1)
                input_ids = torch.cat([input_ids, extra_token], dim=1)
                n_generated += 1
                if self.save_log_callback is not None:
                    log_entries.append(
                        {
                            "step": n_generated,
                            "token_id": extra_token.item(),
                            "token_text": self.tokenizer.decode(extra_token[0]),
                            "draft_prob": None,
                            "target_prob": None,
                            "lambda": None,
                            "prediction": None,
                            "accept_ratio": None,
                            "accepted": "bonus",
                            "entropy": None,
                        }
                    )

        generated_text = self.tokenizer.decode(
            input_ids[0][input_len:], skip_special_tokens=True
        )

        if self.save_log_callback is not None:
            self.save_log_callback(
                log_entries, draft_forward_count, verify_forward_count
            )

        stats = {
            "draft_forward_count": draft_forward_count,
            "verify_forward_count": verify_forward_count,
            "total_generated_tokens": n_generated,
        }
        return generated_text, stats
