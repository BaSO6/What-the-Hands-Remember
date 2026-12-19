"""CPU-only synthetic interface and derivative tests. No OpenVLA calls."""
import math
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("optional torch dependency missing")

if __package__:
    from .prefix_scores import PrefixScorer
else:
    from prefix_scores import PrefixScorer


class TinyLM(torch.nn.Module):
    config = SimpleNamespace(vocab_size=5, num_hidden_layers=1)

    def __init__(self):
        super().__init__()
        self.seen = []
        self.detach_logits = False

    def forward(self, input_ids, past_key_values, use_cache, return_dict, attention_mask, position_ids):
        ((k, v),) = past_key_values
        n = k.shape[2]
        assert input_ids.shape == (1, 1) and position_ids.item() == n
        assert use_cache and return_dict and attention_mask.shape == (1, n+1)
        token = input_ids.item()
        self.seen.append(token)
        new = k.new_full((1, 1, 1, 1), 0.05 * token)
        k, v = torch.cat((k, new), 2), torch.cat((v, new.square()), 2)
        # All prefix tokens and both cache sides affect the next conditional.
        x = (k.softmax(dim=2)*v).sum()
        logits = torch.stack([x, -x, x*2, x*token, 1+x]).reshape(1, 1, 5)
        if self.detach_logits:
            logits = logits.detach()
        return SimpleNamespace(logits=logits, past_key_values=((k, v),))


class TestPrefixScorer(unittest.TestCase):
    def setUp(self):
        self.lm = TinyLM().eval()
        with torch.inference_mode():
            k = torch.tensor([.2, -.4], dtype=torch.float64).reshape(1, 1, 2, 1)
            self.cache = ((k, k.flip(2)),)
            self.first = torch.arange(5, dtype=torch.float64)
        self.s = PrefixScorer(self.lm, self.cache, self.first, prompt_length=2, action_ids=range(4))
        self.tokens = [1, 0, 2, 0, 1, 2, 3]
        self.d = torch.tensor([1., -.5], dtype=torch.float64).reshape(1, 1, 2, 1)

    def test_own_prefix_and_full_vocab(self):
        p = self.s.logp(self.tokens)
        other = [1, 2, *self.tokens[2:]]
        self.assertNotEqual(p, self.s.logp(other))
        self.assertEqual(self.lm.seen, self.tokens[:6] + other[:6])
        self.assertEqual(p, self.s.logp(self.tokens))
        # Independent scalar recomputation. Even token 4 (excluded from
        # action IDs) stays in every denominator.
        expected = 1 - math.log(sum(math.exp(i) for i in range(5)))
        keys, values = [.2, -.4], [-.4, .2]
        for token, target in zip(self.tokens, self.tokens[1:]):
            keys.append(.05*token)
            values.append(keys[-1]**2)
            weights = [math.exp(k) for k in keys]
            x = sum(w*v for w, v in zip(weights, values)) / sum(weights)
            logits = [x, -x, 2*x, token*x, 1+x]
            expected += logits[target] - math.log(sum(math.exp(y) for y in logits))
        self.assertAlmostEqual(p, expected, places=12)

    def test_scores_and_alias_mass(self):
        q = self.s.logp(self.tokens)
        q2 = self.s.logp(self.tokens[:-1]+[1])
        union = self.s.logp(self.tokens, terminal_ids=[1, 3])
        self.assertAlmostEqual(union, math.log(math.exp(q)+math.exp(q2)), places=12)
        for kind in ("K", "V"):
            args = dict(layer=0, kind=kind, direction=self.d, h=1e-5, terminal_ids=[1, 3])
            r = self.s.directional(self.tokens, **args)
            self.assertEqual(r["logp"], union)
            self.assertAlmostEqual(r["terms"][0], self.first.log_softmax(-1)[1].item())
            self.assertGreater(abs(r["score"]), 1e-5)
            self.assertAlmostEqual(r["score"], r["finite_difference"], places=8)
            self.assertGreater((r["plus"]-r["minus"])*r["score"], 0)
            reverse = self.s.directional(self.tokens, **dict(args, direction=-self.d))
            self.assertAlmostEqual(reverse["score"], -r["score"])
            self.assertEqual(reverse["plus"], r["minus"])
            self.assertEqual(self.s.logp(self.tokens), q)

    def test_bad_inputs(self):
        for seq in [self.tokens[:6], self.tokens + [1], [4]*7, [1.5]*7, [-1]*7]:
            with self.assertRaises(ValueError):
                self.s.logp(seq)
        for group in [[], [1], [3, 3], [3, -1]]:
            with self.assertRaises(ValueError):
                self.s.logp(self.tokens, terminal_ids=group)
        with self.assertRaises(ValueError):
            PrefixScorer(self.lm, self.cache, self.first, prompt_length=1, action_ids=range(4))
        args = dict(layer=0, kind="K", direction=self.d, h=1e-4)
        for edit in [dict(h=0), dict(layer=-1), dict(kind="Q"), dict(direction=self.d[0])]:
            with self.assertRaises(ValueError):
                self.s.directional(self.tokens, **dict(args, **edit))
        self.lm.detach_logits = True
        with self.assertRaises(RuntimeError):
            self.s.directional(self.tokens, **args)


if __name__ == "__main__":
    unittest.main()
