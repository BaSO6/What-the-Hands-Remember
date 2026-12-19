"""Optional torch adapter for a single *unpadded* E1/Llama legacy prefill.

Instantiate PrefixScorer(policy.model.language_model, prefill.past_key_values,
prefill.logits[0,-1], prompt_length=n) with the LM output at the end of the
multimodal prompt. n includes image tokens. Use all layers, before any action
token was consumed. A saved two-layer final-cache trace is insufficient.

The edit is downstream of the first logits. b1 affects the prefix but its own
log probability has zero cache derivative. Scores are absolute, unmasked,
unit-temperature LM log probabilities, not frequencies under greedy decoding.
Verify native replay separately before using this adapter for measurements.
"""
import inspect
import math
from numbers import Integral

import torch


def _ids(values, allowed):
    values = tuple(values)
    if not values or any(isinstance(i, bool) or not isinstance(i, Integral)
                         or i not in allowed for i in values):
        raise ValueError("expected nonempty integer token IDs in the allowed set")
    return tuple(map(int, values))


def _check_cache(cache, n, layers, device):
    if not isinstance(cache, tuple) or not cache or len(cache) != layers:
        raise ValueError("expected a legacy tuple with all decoder layers")
    for pair in cache:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("expected one (K,V) pair per layer")
        for x in pair:
            if (not torch.is_tensor(x) or x.ndim != 4 or x.shape[0] != 1
                    or x.shape[-2] != n or not x.is_floating_point()
                    or x.device != device or x.numel() == 0):
                raise ValueError("expected single-device [1,heads,length,width] cache")
        if pair[0].shape != pair[1].shape or pair[0].dtype != pair[1].dtype:
            raise ValueError("incompatible K/V tensors")


def capture_prefill(lm, predict, *, action_ids=range(31744, 32000)):
    """Call a frozen seven-step greedy predictor once, returning (pred, scorer).

    For E1, use capture_prefill(policy.model.language_model,
    lambda: policy.predict(frame, language)). The callback returns a mapping
    with 'tokens'. Only the all-layer prompt cache and first logits survive.
    Run outside inference_mode, on a model without concurrent requests.
    """
    if torch.is_inference_mode_enabled() or lm.training or any(p.requires_grad for p in lm.parameters()):
        raise ValueError("call outside inference_mode with a frozen eval() model")
    greedy, first = [], {}

    def collect(module, args, kwargs, out):
        inputs = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
        ids, embeds = inputs.get("input_ids"), inputs.get("inputs_embeds")
        seq = ids if ids is not None else embeds
        if seq is None or seq.shape[0] != 1 or out.logits.shape != (1, seq.shape[1], lm.config.vocab_size):
            raise ValueError("expected one unpadded LM input")
        j = len(greedy)
        if not j:
            if inputs.get("past_key_values") is not None:
                raise ValueError("expected a fresh prefill")
            first.update(n=seq.shape[1], logits=out.logits[0, -1].detach().clone(),
                         cache=out.past_key_values)
        elif ids is None or ids.shape != (1, 1) or ids.item() != greedy[-1]:
            raise ValueError("expected the preceding greedy token as the next LM input")
        length = first["n"] + j
        mask = inputs.get("attention_mask")
        if mask is not None and (mask.shape != (1, length) or not (mask == 1).all()):
            raise ValueError("only unpadded, contiguous prompt and suffix supported")
        for name in ("position_ids", "cache_position"):
            pos = inputs.get(name)
            if pos is not None and not torch.equal(pos.flatten(), torch.arange(
                    length - seq.shape[1], length, device=pos.device)):
                raise ValueError("nonstandard position sequence")
        _check_cache(out.past_key_values, length, lm.config.num_hidden_layers, seq.device)
        greedy.append(out.logits[0, -1].argmax().item())

    hook = lm.register_forward_hook(collect, with_kwargs=True)
    try:
        with torch.inference_mode():
            pred = predict()
    finally:
        hook.remove()
    allowed = frozenset(_ids(action_ids, range(lm.config.vocab_size)))
    if len(greedy) != 7 or tuple(greedy) != _ids(pred["tokens"], allowed):
        raise ValueError("seven greedy LM predictions must match the reported tokens")
    return pred, PrefixScorer(lm, first["cache"], first["logits"],
                              prompt_length=first["n"], action_ids=allowed)


class PrefixScorer:
    """Frozen single-device LM. Supply Python integer IDs, not action values."""

    def __init__(self, lm, cache, first_logits, *, prompt_length,
                 action_ids=range(31744, 32000)):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("construct the scorer outside inference_mode")
        if lm.training or any(p.requires_grad for p in lm.parameters()):
            raise ValueError("use a frozen eval() language model")
        if not isinstance(prompt_length, int) or prompt_length <= 0:
            raise ValueError("provide the original multimodal prefill length")
        if (not torch.is_tensor(first_logits) or not first_logits.is_floating_point()
                or first_logits.shape != (lm.config.vocab_size,)):
            raise ValueError("provide prefill.logits[0,-1] over the full vocabulary")
        self.lm, self.n, self.device = lm, prompt_length, first_logits.device
        self.allowed = frozenset(_ids(action_ids, range(first_logits.numel())))
        _check_cache(cache, self.n, lm.config.num_hidden_layers, self.device)
        # Inference tensors need ordinary copies for backward. No gradient
        # should flow into the original prompt computation or weights.
        self.first = first_logits.detach().clone()
        self.cache = tuple(tuple(x.detach().clone() for x in pair) for pair in cache)
        if not torch.stack([torch.isfinite(x).all() for pair in self.cache for x in pair]).all():
            raise ValueError("nonfinite prefill")

    def _terms(self, tokens, terminal_ids, cache, watch=None):
        ids = _ids(tokens, self.allowed)
        if len(ids) != 7:
            raise ValueError("need exactly seven tokens")
        last = (ids[-1],) if terminal_ids is None else _ids(terminal_ids, self.allowed)
        if len(set(last)) != len(last) or ids[-1] not in last:
            raise ValueError("terminal union must contain its representative once and no duplicates")
        logits = self.first
        terms = []
        for j, token in enumerate(ids):
            if j:
                # Advance with this candidate's b_j to predict b_(j+1).
                length = self.n + j
                out = self.lm(
                    input_ids=torch.tensor([[ids[j-1]]], device=self.device),
                    past_key_values=cache, use_cache=True, return_dict=True,
                    attention_mask=torch.ones(1, length, dtype=torch.long, device=self.device),
                    position_ids=torch.tensor([[length-1]], device=self.device))
                cache = out.past_key_values
                _check_cache(cache, length, len(self.cache), self.device)
                if out.logits.shape != (1, 1, self.first.numel()):
                    raise ValueError("expected exactly one full vocabulary prediction")
                logits = out.logits[0, 0]
                if watch is not None and torch.is_grad_enabled():
                    layer, index = watch
                    if not logits.requires_grad or not cache[layer][index].requires_grad:
                        raise RuntimeError("decoder detached logits or cache during teacher forcing")
            logp = torch.log_softmax(logits.double(), dim=-1)
            terms.append(logp[token] if j < 6 else torch.logsumexp(logp[list(last)], 0))
        terms = torch.stack(terms)
        if not torch.isfinite(terms).all():
            raise ValueError("nonfinite log probability")
        return terms

    @torch.no_grad()
    def logp(self, tokens, *, terminal_ids=None):
        """Log P(b1:7), optionally summing a supplied set at the final step.

        Verify the terminal IDs all decode to the intended gripper value and
        are exhaustive for that event. Earlier aliases require separate paths.
        """
        return self._terms(tokens, terminal_ids, self.cache).sum().item()

    def directional(self, tokens, *, layer, kind, direction, h, terminal_ids=None):
        """At one zero-based layer, differentiate log P along K+t*d or V+t*d.

        h is a positive step, in units of the supplied (unnormalized) direction.
        BF16 rounding can invalidate local predictions. Inspect the returned
        finite differences over a range of h before drawing conclusions.
        """
        if torch.is_inference_mode_enabled():
            raise RuntimeError("directional needs autograd outside inference_mode")
        if not isinstance(layer, int) or not 0 <= layer < len(self.cache) or kind not in ("K", "V"):
            raise ValueError("choose one existing layer and K or V")
        if not math.isfinite(h) or h <= 0:
            raise ValueError("h must be finite and positive")
        index = int(kind == "V")
        x = self.cache[layer][index]
        if (not torch.is_tensor(direction) or not direction.is_floating_point()
                or direction.shape != x.shape or direction.device != x.device):
            raise ValueError("direction must match the selected cache shape and device")
        d = direction.detach().clone().to(torch.promote_types(x.dtype, torch.float32))
        if not torch.isfinite(d).all() or not d.any():
            raise ValueError("use a finite nonzero direction")
        tokens = tuple(tokens)
        terminal_ids = None if terminal_ids is None else tuple(terminal_ids)

        def run(t):
            cache = list(self.cache)
            pair = list(cache[layer])
            pair[index] = (x + t*d).to(x.dtype)
            cache[layer] = tuple(pair)
            return self._terms(tokens, terminal_ids, tuple(cache), watch=(layer, index))

        with torch.enable_grad():
            t = d.new_zeros((), requires_grad=True)
            terms = run(t)
            value = terms.sum()
            if not value.requires_grad:
                raise RuntimeError("the selected cache is disconnected from the logits")
            score, = torch.autograd.grad(value, t)
            if not torch.isfinite(score):
                raise ValueError("nonfinite score")
        with torch.no_grad():
            minus = run(-h).sum().item()
            plus = run(h).sum().item()
        return dict(logp=value.item(), terms=terms.detach().tolist(), score=score.item(),
                    minus=minus, plus=plus, finite_difference=(plus-minus)/(2*h))
