"""Optional random CPU Llama test. No weights, images or tokenizer downloaded."""
import unittest
from importlib import metadata

try:
    supported = metadata.version("transformers") == "4.40.1"
    metadata.version("torch")
except metadata.PackageNotFoundError:
    supported = False


@unittest.skipUnless(supported, "requires torch and transformers==4.40.1")
class LlamaCheck(unittest.TestCase):
    def test_sdpa_cache(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        if __package__:
            from .prefix_scores import capture_prefill
        else:
            from prefix_scores import capture_prefill

        cfg = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64,
                          attn_implementation="sdpa", eos_token_id=None, pad_token_id=0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            lm = LlamaForCausalLM(cfg).cpu().eval().requires_grad_(False)
        self.assertEqual(type(lm.model.layers[0].self_attn).__name__, "LlamaSdpaAttention")
        prompt = torch.tensor([[1, 7, 5, 20, 9]])
        embeds = lm.get_input_embeddings()(prompt)

        def predict():
            ids = lm.generate(inputs_embeds=embeds, attention_mask=torch.ones_like(prompt),
                              do_sample=False, use_cache=True, max_new_tokens=7)
            return {"tokens": ids[0, -7:].tolist()}

        baseline = predict()
        pred, s = capture_prefill(lm, predict, action_ids=range(cfg.vocab_size))
        self.assertEqual(baseline, pred)
        self.assertEqual(len(lm._forward_hooks), 0)
        # Force a new first token and suffix, then recompute all seven
        # conditionals independently in a single uncached causal pass.
        other = [(t+1) % cfg.vocab_size for t in pred["tokens"]]
        for seq in (pred["tokens"], other):
            full = torch.cat((prompt, torch.tensor([seq[:-1]])), dim=1)
            logits = lm(input_ids=full, use_cache=False).logits[0, -7:].double()
            logp = logits.log_softmax(-1)[torch.arange(7), seq]
            self.assertAlmostEqual(s.logp(seq), logp.sum().item(), delta=1e-6)

        rng = torch.Generator().manual_seed(30)
        for side in ("K", "V"):
            d = torch.randn(s.cache[0][0].shape, generator=rng)
            d /= d.norm()
            r = s.directional(other, layer=0, kind=side, direction=d, h=0.01)
            self.assertGreater(abs(r["score"]), 1e-4)
            self.assertAlmostEqual(r["score"], r["finite_difference"], delta=1e-5)
            self.assertAlmostEqual(r["terms"][0], logp[0].item(), delta=1e-6)
            if __name__ == "__main__":
                print(side, "score", r["score"], "central difference", r["finite_difference"])

        with self.assertRaisesRegex(ValueError, "seven greedy"):
            capture_prefill(lm, lambda: {"tokens": predict()["tokens"][:-1]},
                            action_ids=range(cfg.vocab_size))
        self.assertEqual(len(lm._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
