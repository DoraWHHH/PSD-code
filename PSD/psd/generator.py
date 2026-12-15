"""Prefix-conditioned speculative sampling, Algorithms S1 and S2."""
import math
import torch


def acceptance(p, q, lam):
    return (lam + (1 - lam) * p / q.clamp_min(1e-9)).clamp(max=1)


def residual(p, q):
    mass = (p - q).clamp_min(0)
    z = mass.sum(-1, keepdim=True)
    return torch.where(z < 1e-9, p, mass / z.clamp_min(1e-9))


def distribution(logits, temperature, top_p=1.0):
    p = (logits.float() / temperature).softmax(-1)
    if top_p == 1:
        return p
    values, ids = p.sort(descending=True)
    values = values.masked_fill(values.cumsum(-1) - values >= top_p, 0)
    return torch.zeros_like(p).scatter(-1, ids, values / values.sum(-1, keepdim=True))


class Cache:
    """Keep the longest reusable prefix on each model."""
    def __init__(self, model, enabled):
        self.model = model
        cfg = getattr(model.config, "text_config", model.config)
        self.enabled = enabled and not getattr(cfg, "sliding_window", None)
        self.kv = None
        self.length = 0

    def forward(self, ids, hidden=False):
        out = self.model(input_ids=ids[:, self.length:].to(self.model.device),
                         past_key_values=self.kv, use_cache=self.enabled,
                         output_hidden_states=hidden, return_dict=True)
        if self.enabled:
            self.kv = out.past_key_values
            self.length = ids.size(1) if self.kv is not None else 0
        return out

    def retain(self, length):
        if self.length <= length:
            return
        if hasattr(self.kv, "crop"):
            self.kv.crop(length)
        elif isinstance(self.kv, tuple):
            self.kv = tuple(tuple(x[..., :length, :] for x in layer) for layer in self.kv)
        else:
            self.kv = None
            length = 0
        self.length = length


class RelaxedSpeculativeGenerator:
    def __init__(self, target_model, draft_model, tokenizer, mlp_classifier=None,
                 temp=0.3, target_temp=0.7, top_p=0.95, lambda_max=1., lambda_min=0.2,
                 static_lambda=False, mlp_layer_idx=-1, save_log_callback=None,
                 entropy_gate_gamma=2., entropy_gate_beta=0.9, entropy_gate_warmup=16,
                 no_entropy_gate=False, use_cache=True):
        if not 0 <= lambda_min <= lambda_max <= 1 or min(temp, target_temp) <= 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid relaxation or sampling parameters")
        if not static_lambda and mlp_classifier is None:
            raise ValueError("Dynamic routing requires a relevance head")
        self.target, self.draft, self.tokenizer = target_model, draft_model, tokenizer
        self.router, self.layer = mlp_classifier, mlp_layer_idx
        self.lo, self.hi, self.static = lambda_min, lambda_max, static_lambda
        self.temp, self.target_temp, self.top_p = temp, target_temp, top_p
        self.gamma, self.beta, self.warmup = entropy_gate_gamma, entropy_gate_beta, entropy_gate_warmup
        self.gate, self.log, self.cache = not no_entropy_gate, save_log_callback, use_cache

    def observe(self, h):
        delta = h - self.mean
        self.var = self.beta * self.var + (1 - self.beta) * delta ** 2 if self.count else 0.
        self.mean = self.mean + (1 - self.beta) * delta if self.count else h
        self.count += 1

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=100, lookahead_k=3):
        if lookahead_k < 1:
            raise ValueError("K must be positive")
        ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.target.device)
        start = ids.size(1)
        stop = start + max_new_tokens
        eos = self.tokenizer.eos_token_id
        draft, target = (Cache(m, self.cache) for m in (self.draft, self.target))
        self.mean = self.var = self.count = 0
        logs, nd, nt = [], 0, 0
        while ids.size(1) < stop:
            block, qs = ids, []
            for _ in range(min(lookahead_k, stop - ids.size(1))):
                logits = draft.forward(block).logits[:, -1]
                q = distribution(logits, self.temp).to(ids.device)
                token = torch.multinomial(q, 1)
                qs.append(q)
                nd += 1
                block = torch.cat((block, token), 1)
                if token.item() == eos:
                    break
            k = len(qs)
            out = target.forward(block, hidden=not self.static)
            nt += 1
            probs = distribution(out.logits[:, -k-1:].to(ids.device), self.target_temp, self.top_p)
            if probs.size(-1) != qs[0].size(-1):
                raise ValueError("Both models must use the same vocabulary")
            if self.static:
                lambdas = probs.new_full((k,), self.hi)
            else:
                states = out.hidden_states[self.layer][:, -k-1:-1]
                scores = self.router(states).reshape(k).to(ids.device).float()
                lambdas = self.lo + (self.hi - self.lo) * scores
            del out
            entropies = -torch.special.xlogy(probs[:, 1:], probs[:, 1:]).sum(-1)[0]
            for i, q in enumerate(qs):
                p, token = probs[:, i], block[:, -k+i].view(1, 1)
                alpha = acceptance(p.gather(1, token), q.gather(1, token), lambdas[i])
                h = entropies[i].item()
                flag = self.gate and self.count >= self.warmup and h > self.mean + self.gamma * math.sqrt(self.var)
                passed = bool(torch.rand_like(alpha) < alpha)
                ok = passed and not flag
                chosen = token if ok else torch.multinomial(residual(p, q), 1)
                ids = torch.cat((ids, chosen), 1)
                if self.log:
                    logs.append(dict(step=ids.size(1)-start, token_id=token.item(),
                                     output_id=chosen.item(), accepted=ok, entropy=h,
                                     H_bar=self.mean, logic_gate_fired=passed and flag,
                                     accept_ratio=alpha.item(), **{"lambda": lambdas[i].item()}))
                if not ok:
                    break
                self.observe(h)
                if token.item() == eos:
                    break
            else:
                if ids.size(1) < stop:
                    bonus = torch.multinomial(probs[:, -1], 1)
                    ids = torch.cat((ids, bonus), 1)
                    if self.log:
                        logs.append(dict(step=ids.size(1)-start, token_id=bonus.item(), accepted="bonus"))
            if ids[0, -1].item() == eos:
                break
            for cache in (draft, target):
                cache.retain(ids.size(1) - 1)
        if self.log:
            self.log(logs, nd, nt)
        return self.tokenizer.decode(ids[0, start:], skip_special_tokens=True), dict(
            draft_forward_count=nd, verify_forward_count=nt, total_generated_tokens=ids.size(1)-start)
