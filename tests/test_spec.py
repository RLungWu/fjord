import importlib.util
import unittest
from tests.test_cache import Template, engine, tiny


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "needs mlx-lm")
class Spec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # This model is float32. The M5 GPU runs multi-row float32 matmul at TF32 precision by
        # default, which flips near ties. The CPU does not, so any difference here is a logic error.
        import mlx.core as mx
        cls.addClassCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)
        cls.mx, cls.model = tiny()

    def run_loop(self, loop, prompt, budget, stop=frozenset()):
        timing = {}
        return list(loop(self.mx, self.model, prompt, stop, budget, timing)), timing

    def test_lookup(self):
        from fjord.loop import Lookup
        seen = Lookup([1, 2, 3, 9, 1, 2, 4, 1, 2])
        self.assertEqual(seen.guess(2), [4, 1])
        seen.append(3)
        self.assertEqual(seen.guess(3), [9, 1, 2])
        self.assertEqual(Lookup([5]).guess(2), [])
        self.assertEqual(Lookup([]).guess(2), [])

    def test_matches_plain_decoding(self):
        from fjord.loop import generate, speculate
        guessed = accepted = 0
        for seed in range(12):
            prompt = [(seed*31+7*i*i) % 23 for i in range(20+seed)]
            for budget in (1, 2, 3, 40):
                want, _ = self.run_loop(generate, prompt, budget)
                got, timing = self.run_loop(speculate, prompt, budget)
                self.assertEqual(got, want)
            guessed += timing["guessed"]
            accepted += timing["accepted"]
        # Both paths must run: some guesses hold and some force a rewind.
        self.assertGreater(accepted, 0)
        self.assertGreater(guessed, accepted)

    def test_stop_inside_an_accepted_guess(self):
        from fjord.loop import generate, speculate
        prompt = [(7*i*i) % 23 for i in range(20)]
        tokens = [t for t, _ in self.run_loop(generate, prompt, 30)[0]]
        for stop in set(tokens):
            want, _ = self.run_loop(generate, prompt, 30, {stop})
            self.assertEqual(self.run_loop(speculate, prompt, 30, {stop})[0], want)

    def test_bad_guesses_never_change_output(self):
        from unittest.mock import patch
        from fjord.loop import Lookup, generate, speculate
        prompt = list(range(30))
        want, _ = self.run_loop(generate, prompt, 25)
        with patch.object(Lookup, "guess", lambda self, n: [198]*n):
            got, timing = self.run_loop(speculate, prompt, 25)
        self.assertEqual(got, want)
        self.assertEqual(timing["accepted"], [t for t, _ in want].count(198))

    def test_turns_reuse_state(self):
        from fjord.loop import Own, Spec
        own, spec = engine(Own, self.mx, self.model), engine(Spec, self.mx, self.model)
        messages = [dict(role="user", content=[(7*i*i) % 23 for i in range(40)])]
        previous = 0
        for i in range(4):
            a, b = {}, {}
            for e, m in ((own, a), (spec, b)):
                try:
                    e.reply(messages, 30, m)
                except ValueError as exc:
                    self.assertEqual(str(exc), "token_limit")
            self.assertEqual(a["output_ids"], b["output_ids"])
            self.assertEqual(b["reused_tokens"], previous)
            previous = b["input_tokens"]-3
            messages = messages+[dict(role="assistant", content=b["output_ids"][:9]),
                                 dict(role="user", content=[(5*i+k) % 23 for k in range(30)])]


if __name__ == "__main__":
    unittest.main()
