import unittest
from scripts.context_limit import build


class Context(unittest.TestCase):
    def test_build(self):
        # About 12 tokens per log line, close to the real tokenizer.
        encode = lambda messages: range(len(messages[0]["content"])//3)
        for target in (512, 2048):
            messages, codes = build(encode, target, 7)
            text = messages[0]["content"]
            self.assertLessEqual(len(encode(messages)), target)
            self.assertGreater(len(encode(messages)), target-20)
            north, south = (text.index(codes[k])/len(text) for k in ("北倉", "南倉"))
            self.assertLess(north, .15)
            self.assertAlmostEqual(south, .5, delta=.06)
            self.assertEqual(build(encode, target, 7), (messages, codes))
            self.assertNotEqual(build(encode, target, 8)[1], codes)


if __name__ == "__main__":
    unittest.main()
