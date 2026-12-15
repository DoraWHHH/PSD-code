import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from psd.generator import RelaxedSpeculativeGenerator, acceptance, residual
from psd.classifier import Router, MLPClassifier, projection
from psd.cli import build_arg_parser, resolve_deprecated_aliases


class Tokens:
    eos_token_id = None

    def encode(self, *args, **kwargs):
        return torch.tensor([[1, 2, 3]])

    def decode(self, ids, **kwargs):
        return ids.tolist()


class PSDTest(unittest.TestCase):
    def test_marginal(self):
        p = torch.tensor([0.6, 0.3, 0.1])
        q = torch.tensor([0.1, 0.4, 0.5])
        for lam in (0., 0.2, 0.6, 1.):
            mass = q * acceptance(p, q, lam)
            torch.testing.assert_close(mass + (1-mass.sum())*residual(p,q), (1-lam)*p+lam*q)
        torch.testing.assert_close(residual(p,p), p)

    def test_cli(self):
        args = resolve_deprecated_aliases(build_arg_parser().parse_args(
            ["--task_name", "scholarly_title", "--static_lambda"]))
        self.assertEqual((args.lambda_max, args.lookahead_k, args.entropy_gate_warmup), (0.6, 3, 16))

    def test_projection(self):
        torch.testing.assert_close(projection(32, "a"), projection(32, "a"))
        self.assertFalse(torch.equal(projection(32, "a"), projection(32, "b")))

    def test_decode(self):
        torch.manual_seed(5)
        cfg = Qwen3Config(vocab_size=32, hidden_size=32, head_dim=8, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        target, draft = [Qwen3ForCausalLM(cfg).eval() for _ in range(2)]
        router = Router(MLPClassifier(), 32, "qwen3").eval()
        for static in (False, True):
            runs = []
            for cache in (False, True):
                torch.manual_seed(9)
                log = []
                g = RelaxedSpeculativeGenerator(target,draft,Tokens(),router,static_lambda=static,
                    lambda_max=0.6, use_cache=cache, entropy_gate_warmup=2,
                    save_log_callback=lambda entries,*_: log.extend(entries))
                result, stats = g.generate("test", 39)
                self.assertEqual(len(result),39)
                self.assertEqual(len(log),39)
                self.assertEqual(g.count,sum(x["accepted"] is True for x in log))
                self.assertTrue(any(x["accepted"] is False for x in log))
                runs.append(result)
            self.assertEqual(*runs)
        tok = Tokens()
        tok.eos_token_id = result[0]
        torch.manual_seed(9)
        self.assertEqual(len(RelaxedSpeculativeGenerator(target,draft,tok,static_lambda=True).generate("x",5)[0]),1)


if __name__ == "__main__":
    unittest.main()
