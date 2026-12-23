import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("mlx"), "needs mlx")
class Loop(unittest.TestCase):
    """Toy network: the next token is the running sum of everything seen, modulo V.
    A dropped, repeated or reordered chunk therefore changes the output."""

    def setUp(self):
        import mlx.core as mx
        self.mx = mx
        self.chunks = []
        test = self

        class Toy:
            def make_cache(self):
                return [SimpleNamespace(state=[mx.array([0])])]

            def __call__(self, tokens, cache):
                test.chunks.append(tokens.shape[1])
                total = cache[0].state[0] + mx.cumsum(tokens, axis=1)
                cache[0].state = [total[:, -1]]
                return mx.eye(97)[(total + 1) % 97]
        self.model = Toy()

    def expected(self, prompt, count):
        total, out = sum(prompt), []
        for _ in range(count):
            out.append((total+1) % 97)
            total += out[-1]
        return out

    def run_loop(self, prompt, stop, budget, **kw):
        from fjord.loop import generate
        return list(generate(self.mx, self.model, prompt, stop, budget, {}, **kw))

    def test_tokens_and_budget(self):
        want = self.expected([3, 5, 7], 6)
        for budget in (1, 2, 6):
            got = self.run_loop([3, 5, 7], set(), budget)
            self.assertEqual([t for t, _ in got], want[:budget])
            self.assertEqual([s for _, s in got], [None]*(budget-1)+["length"])

    def test_stop(self):
        want = self.expected([3], 5)
        got = self.run_loop([3], {want[2]}, 5)
        self.assertEqual(got, [(want[0], None), (want[1], None), (want[2], "stop")])
        # A stop token on the last allowed step still counts as a stop.
        self.assertEqual(self.run_loop([3], {want[2]}, 3)[-1], (want[2], "stop"))

    def test_chunks(self):
        prompt = list(range(4500))
        self.assertEqual(self.run_loop(prompt, set(), 2)[0][0], self.expected(prompt, 1)[0])
        self.assertEqual(self.chunks[:4], [2048, 2048, 403, 1])

    def test_guard_and_empty(self):
        def stop():
            raise RuntimeError("memory stop")
        with self.assertRaisesRegex(RuntimeError, "memory stop"):
            self.run_loop([1, 2], set(), 3, check=stop)
        for prompt, budget in (([], 1), ([1], 0)):
            with self.assertRaises(ValueError):
                self.run_loop(prompt, set(), budget)


if __name__ == "__main__":
    unittest.main()
