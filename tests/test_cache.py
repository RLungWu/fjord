import importlib.util
import unittest
from types import SimpleNamespace


def tiny():
    """Random two-interval Qwen3.5 with real layer types: 6 linear and 2 attention layers."""
    import mlx.core as mx
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    mx.random.seed(0)
    model = TextModel(TextModelArgs(model_type="qwen3_5_text", hidden_size=64, intermediate_size=96,
        num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=200,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
        rope_parameters=dict(type="default", mrope_section=[2, 1, 1], rope_theta=10000, partial_rotary_factor=0.25)))
    model.eval()
    mx.eval(model.parameters())
    return mx, model


class Template:
    """Message content is a token list. Mimics a think block that exists only in the prompt."""
    eos_token_ids = {199}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        ids = []
        for m in messages:
            ids += [190 if m["role"] == "assistant" else 191, *m["content"], 199]
        return ids + ([190, 195, 196] if add_generation_prompt else [])

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


def engine(cls, mx, model):
    e = cls.__new__(cls)
    e.mx, e.model, e.tokenizer, e.watch, e.stop_ids = mx, model, Template(), None, frozenset({199})
    return e


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "needs mlx-lm")
class Cache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mx, cls.model = tiny()

    def turn(self, e, messages, budget=12):
        metrics = {}
        try:
            e.reply(messages, budget, metrics)
        except ValueError as exc:
            self.assertEqual(str(exc), "token_limit")
        return metrics

    def test_turns_match_uncached(self):
        from fjord.loop import Cached, Own
        own, cached = engine(Own, self.mx, self.model), engine(Cached, self.mx, self.model)
        messages = [dict(role="user", content=list(range(1, 40)))]
        previous = 0
        # Long enough to grow the 256-step KV buffer after a rewind.
        for i in range(6):
            a, b = self.turn(own, messages), self.turn(cached, messages)
            self.assertEqual(a["output_ids"], b["output_ids"])
            self.assertEqual(b["reused_tokens"], previous)
            previous = b["input_tokens"]-3
            messages = messages+[dict(role="assistant", content=b["output_ids"][:5]),
                                 dict(role="user", content=[(7*i+k) % 180 for k in range(90)])]

    def test_snapshot_rewinds_logits(self):
        from fjord.loop import new_state, restore, snapshot
        mx, model = self.mx, self.model
        state = new_state(model)
        model(mx.array([list(range(20))]), cache=state)
        mx.eval([c.state for c in state])
        saved = snapshot(state)
        first = model(mx.array([[5, 6, 7]]), cache=state)
        mx.eval(first)
        for _ in range(3):
            mx.eval(model(mx.array([[9]*100]), cache=state))
        restore(state, saved)
        self.assertTrue(mx.array_equal(first, model(mx.array([[5, 6, 7]]), cache=state)))

    def test_changed_history_is_not_reused(self):
        from fjord.loop import Cached, Own
        own, cached = engine(Own, self.mx, self.model), engine(Cached, self.mx, self.model)
        self.turn(cached, [dict(role="user", content=[1, 2, 3, 4])])
        for content in ([1, 2, 9, 4, 5], [1, 2]):
            other = [dict(role="user", content=content)]
            got = self.turn(cached, other)
            self.assertEqual(got["reused_tokens"], 0)
            self.assertEqual(got["output_ids"], self.turn(own, other)["output_ids"])

    def test_interrupted_turn_drops_state(self):
        from fjord.loop import Cached
        cached = engine(Cached, self.mx, self.model)
        messages = [dict(role="user", content=[1, 2, 3])]
        self.turn(cached, messages)
        def stop():
            raise RuntimeError("memory stop")
        cached.watch = SimpleNamespace(check=stop)
        with self.assertRaises(RuntimeError):
            cached.reply(messages+[dict(role="user", content=[4])], 5, {})
        self.assertIsNone(cached.saved)

    def test_task_boundary_resets(self):
        from fjord.agent import run
        calls = []
        class Fake:
            def reset(self): calls.append("reset")
            def reply(self, *args):
                calls.append("reply")
                return '{"final":null}'
        fake = Fake()
        run(fake, "fixtures")
        run(fake, "fixtures")
        self.assertEqual(calls, ["reset", "reply"]*2)


if __name__ == "__main__":
    unittest.main()
