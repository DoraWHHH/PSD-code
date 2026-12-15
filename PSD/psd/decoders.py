"""
Reference decoders used as baselines.

* :func:`standard_generate` is the OPPU plain-decoding baseline.
* :func:`cope_generate`     is the CoPE contrastive-decoding baseline.

Both functions are deterministic-up-to-sampling reproductions of the
original code paths and are kept here so the inference script has a
single, well-tested implementation to call into.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def standard_generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    repetition_penalty: float = 1.0,
    temperature: float = 0.1,
) -> str:
    """OPPU baseline: standard top-p / top-k sampling from a single model.

    Parameters
    ----------
    model, tokenizer : transformers objects.
    prompt : str
    max_new_tokens : int
    repetition_penalty, temperature : standard sampling controls.

    Returns
    -------
    str
        The decoded continuation, with the prompt stripped.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            top_k=10,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    ).strip()


def cope_generate(
    base_model,
    user_model,
    tokenizer,
    prompt: str,
    alpha: float,
    tau: float,
    max_new_tokens: int,
    repetition_penalty: float = 1.0,
    debug: bool = False,
) -> str:
    """CoPE contrastive decoding: greedy argmax of a contrastive reward.

    The reward at each step is

        r(t) = log p_user(t) - alpha * log p_base(t),

    masked by an *adaptive plausibility* constraint that drops tokens
    whose user-model probability is below ``tau`` times the maximum.

    Parameters
    ----------
    base_model, user_model :
        Base (non-personalised) and user-personalised LMs sharing the
        same tokenizer.
    alpha : float
        Contrastive strength.
    tau : float
        Plausibility threshold in [0, 1].
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(base_model.device)
    generated = input_ids.clone()

    for step in range(max_new_tokens):
        with torch.no_grad():
            base_outputs = base_model(generated)
            user_outputs = user_model(generated)

        base_logits = base_outputs.logits[:, -1, :]
        user_logits = user_outputs.logits[:, -1, :]

        if repetition_penalty != 1.0 and step > 0:
            for token_id in set(generated[0].tolist()):
                base_logits[0, token_id] /= repetition_penalty
                user_logits[0, token_id] /= repetition_penalty

        base_probs = F.softmax(base_logits, dim=-1)
        user_probs = F.softmax(user_logits, dim=-1)

        max_user_prob = user_probs.max().item()
        mask = user_probs[0] >= tau * max_user_prob

        log_user = torch.log(user_probs + 1e-10)
        log_base = torch.log(base_probs + 1e-10)
        reward = log_user - alpha * log_base
        reward[0, ~mask] = -float("inf")

        next_token_id = reward.argmax(dim=-1).unsqueeze(0)

        if next_token_id.item() == tokenizer.eos_token_id:
            break

        generated = torch.cat([generated, next_token_id], dim=-1)

        if generated.shape[1] >= input_ids.shape[1] + max_new_tokens:
            break

    return tokenizer.decode(
        generated[0][input_ids.shape[1]:], skip_special_tokens=True
    ).strip()
