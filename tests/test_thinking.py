import unittest
from types import SimpleNamespace
from fjord.backend import MLX


class Thinking(unittest.TestCase):
    def test_boundary(self):
        model = MLX.__new__(MLX)
        model.watch = None
        model.encode = lambda messages: [1]
        def reply(chunks, stop="stop"):
            model.stream = lambda *args, **kwargs: (
                SimpleNamespace(text=s, generation_tokens=i, finish_reason=stop if i==len(chunks) else None)
                for i,s in enumerate(chunks,1))
            return model.reply([], 10, {})
        model.model = model.tokenizer = None
        model.thinking = True
        self.assertEqual(reply(['{"tool":"fake"}','</thi','nk>',' {"final":null}']), '{"final":null}')
        with self.assertRaisesRegex(ValueError,"token_limit"):
            reply(['{"tool":"fake"}'], "length")
        with self.assertRaisesRegex(ValueError,"missing_think_end"):
            reply(['{"tool":"fake"}'])
        model.thinking = False
        self.assertEqual(reply(['{"final":null}']), '{"final":null}')

    def test_distance(self):
        from fjord.diagnose import gap
        self.assertEqual(gap("demo", dict(source="runs.csv",id="r04",correct=90,total=100)),0)
        self.assertEqual(gap("multi",dict(source="test.csv",id="d",correct=92,total=100)),3)
        self.assertIsNone(gap("demo",dict(source="runs.csv",id="r02",correct=100,total=100)))
        self.assertIsNone(gap("empty", None))

    def test_replay_uses_only_observed_files(self):
        from fjord.agent import Mock, run
        from fjord.diagnose import replay_ranking
        from fjord.grading import CASES
        trace = run(Mock(), CASES["multi"])
        trace["case"] = "multi"
        trace["final"] = None
        self.assertTrue(replay_ranking(trace))
        self.assertIsNone(trace["final"])
        trace["events"].pop()
        self.assertFalse(replay_ranking(trace))
