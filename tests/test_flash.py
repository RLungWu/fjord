import importlib.util
import unittest

from tests.test_cache import tiny

CONFIG = dict(architectures=["DFlashDraftModel"], hidden_size=64, intermediate_size=96, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6, sliding_window=20, rope_parameters=dict(rope_theta=10000),
              layer_types=["sliding_attention", "full_attention"],
              dflash_config=dict(block_size=8, mask_token_id=198, target_layer_ids=[1, 3, 6]))


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "needs mlx-lm")
class FlashTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        from fjord.flash import Draft
        cls.device = mx.default_device()
        mx.set_default_device(mx.cpu)  # Same precision for every width.
        cls.mx, cls.model = tiny()
        cls.draft = Draft(CONFIG)
        mx.eval(cls.draft.parameters())
        cls.prompt = [(7*i) % 180 for i in range(40)]

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_default_device(cls.device)

    def plain(self, budget, stop=frozenset()):
        from fjord.loop import generate
        return list(generate(self.mx, self.model, self.prompt, stop, budget, {}))

    def flash(self, budget, draft=None, stop=frozenset(), block=None):
        from fjord.flash import generate
        timing = {}
        return list(generate(self.model, draft or self.draft, self.prompt, stop, budget, timing, block=block)), timing

    def cheat(self, truth, right):
        """Draft that knows the answer and is wrong after a chosen number of guesses each round."""
        test, draft = self, self.draft

        class Cheat:
            block, taps, new_context, absorb = 8, draft.taps, staticmethod(draft.new_context), staticmethod(draft.absorb)
            rounds = 0

            def propose(self, newest, count, context, text):
                at = context[0].offset-len(test.prompt)+1
                good = right[self.rounds % len(right)]
                self.rounds += 1
                out = [truth[at+i] if at+i < len(truth) else 0 for i in range(count)]
                return test.mx.array([[t if i < good else (t+1) % 200 for i, t in enumerate(out)]])
        return Cheat()

    def test_forward_matches_model(self):
        from fjord.flash import forward
        from fjord.loop import new_state
        mx = self.mx
        a, b = new_state(self.model), new_state(self.model)
        for part in (self.prompt, [5], [6, 7, 8]):
            want = self.model(mx.array([part]), cache=a)
            last, hidden = forward(self.model, mx.array([part]), b, (1, 3, 6))
            self.assertTrue(mx.array_equal(want, self.model.lm_head(last)))
            self.assertEqual(hidden.shape, (1, len(part), 192))

    def test_random_draft_never_changes_output(self):
        for budget in (1, 2, 9, 60):
            self.assertEqual(self.flash(budget)[0], self.plain(budget))

    def test_every_partial_accept_rewinds_exactly(self):
        want = self.plain(70)
        truth = [t for t, _ in want]
        for right in ([0], [1], [3], [7], [0, 7, 2, 5, 1, 6, 4, 3]):
            got, timing = self.flash(70, self.cheat(truth, right))
            self.assertEqual(got, want, right)
        self.assertLess(timing["rounds"], 25)
        self.assertIn(4, timing["accepts"])

    def test_rewound_state_equals_direct_state(self):
        from fjord.flash import forward, rewind
        from fjord.loop import new_state
        mx = self.mx
        for keep in (1, 2, 5, 8):
            a, b = new_state(self.model), new_state(self.model)
            record, block = [], list(range(20, 28))
            for s in (a, b):
                forward(self.model, mx.array([self.prompt]), s, (1,))
            forward(self.model, mx.array([block]), a, (1,), record)
            rewind(a, record, keep, 8)
            forward(self.model, mx.array([block[:keep]]), b, (1,))
            probe = [forward(self.model, mx.array([[9, 11]]), s, (1,))[0] for s in (a, b)]
            self.assertLess(mx.abs(probe[0]-probe[1]).max().item(), 1e-4)

    def test_slack_accepts_only_near_choices(self):
        from unittest.mock import patch
        from fjord import flash
        mx = self.mx
        for slack in (0.3, 1.0):
            timing = {}
            with patch.object(flash, "TOP", 50):  # The random draft rarely hits the top 3 of 200.
                out = [t for t, _ in flash.generate(self.model, self.draft, self.prompt, frozenset(), 60, timing, slack=slack)]
            scores = self.model(mx.array([self.prompt+out]))[0, len(self.prompt)-1:-1]
            gaps = [(row.max()-row[t]).item() for row, t in zip(scores, out)]
            differ = [i for i, (row, t) in enumerate(zip(scores, out)) if mx.argmax(row).item() != t]
            self.assertEqual(differ, timing["loose"])
            self.assertLessEqual(max(gaps), slack+1e-3)
        self.assertGreater(len(differ), 0)
        self.assertEqual([t for t, _ in flash.generate(self.model, self.draft, self.prompt, frozenset(), 60, {}, slack=0.0)],
                         [t for t, _ in self.plain(60)])

    def test_stop_inside_block(self):
        truth = [t for t, _ in self.plain(30)]
        stop = frozenset({truth[11]})
        self.assertEqual(self.flash(30, self.cheat(truth, [7]), stop)[0], self.plain(30, stop))

    def test_context_growth_matches_one_pass(self):
        mx, hidden = self.mx, self.mx.random.normal((1, 30, 192))
        one, many = self.draft.new_context(), self.draft.new_context()
        self.draft.absorb(hidden, one)
        for i, j in ((0, 11), (11, 12), (12, 30)):
            self.draft.absorb(hidden[:, i:j], many)
        a, b = (self.draft.propose(3, 5, c, self.model) for c in (one, many))
        self.assertEqual(a.tolist(), b.tolist())

    def test_turns_match_uncached_and_reuse(self):
        from fjord.flash import Flash
        from fjord.loop import Own
        from tests.test_cache import engine
        own, flash = engine(Own, self.mx, self.model), engine(Flash, self.mx, self.model)
        flash.draft = self.draft
        messages, previous = [dict(role="user", content=list(range(1, 40)))], 0
        for i in range(5):
            got = []
            for e in (own, flash):
                got.append({})
                try:
                    e.reply(messages, 14, got[-1])
                except ValueError as exc:
                    self.assertEqual(str(exc), "token_limit")
            a, b = got
            self.assertEqual(a["output_ids"], b["output_ids"])
            self.assertEqual(b["reused_tokens"], previous)
            previous = b["input_tokens"]-3
            # The draft's context must match one built from nothing, or it would guess worse unnoticed.
            state = flash.saved[1]
            self.assertGreaterEqual(state[-1].offset, previous)
            fresh = engine(Flash, self.mx, self.model)
            fresh.draft, c = self.draft, {}
            try:
                fresh.reply(messages, 14, c)
            except ValueError:
                pass
            self.assertEqual(b["accepts"], c["accepts"])
            messages = messages+[dict(role="assistant", content=b["output_ids"][:5]),
                                 dict(role="user", content=[(7*i+k) % 180 for k in range(90)])]


if __name__ == "__main__":
    unittest.main()
