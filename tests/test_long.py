import copy
import json
import unittest

from fjord.long import CLEARED, Oracle, grade, run, trim
from scripts.build_long import ROOT, materialize

ANSWERS = {k: v for g in ("dev", "formal") for k, v in json.loads((ROOT/f"{g}.json").read_text()).items()}


class Script:
    """Plays fixed replies, then hands over to the oracle."""
    def __init__(self, *replies):
        self.replies, self.oracle, self.seen = list(replies), Oracle(), []

    def reply(self, messages, budget, metrics):
        self.seen.append(messages)
        if messages[-1]["content"].endswith("下一份要讀的檔名。"):
            return '{"note":"筆記"}'
        return self.replies.pop(0) if self.replies else self.oracle.reply(messages, budget, metrics)


class Long(unittest.TestCase):
    name = "dev-20-9002"

    def setUp(self):
        self.answer = ANSWERS[self.name]

    def play(self, *replies, policy="full"):
        trace = run(Script(*replies), ROOT/self.name, self.answer, policy)
        return trace, grade(self.answer, trace)

    def test_files_match_generator(self):
        for path, text in materialize().items():
            self.assertEqual(path.read_text(), text)

    def test_oracle_solves_all_in_exact_calls(self):
        for name, answer in ANSWERS.items():
            trace = run(Oracle(), ROOT/name, answer)
            result = grade(answer, trace)
            self.assertTrue(result["complete"], name)
            self.assertEqual((result["calls"], result["first_error"], result["repeats"]), (answer["calls"], None, 0))

    def test_final_mistakes_fail(self):
        trace, _ = self.play()
        for change in (lambda f: f["state"].update(batch=1), lambda f: f["voided"].pop(), lambda f: f["state"].pop("room"),
                       lambda f: f.update(voided=None), lambda f: f.update(state=[]), lambda f: f["voided"].append(3)):
            bad = copy.deepcopy(trace)
            change(bad["final"])
            result = grade(self.answer, bad)
            self.assertFalse(result["complete"])
            self.assertEqual(result["first_error"], 21)

    def test_early_answer_and_nulls(self):
        for final in (None, 3, {}, {"state": None, "voided": []}):
            trace, result = self.play(json.dumps({"final": final}))
            self.assertFalse(result["complete"])
            self.assertFalse(result["all_read"])
        # Right answer without doing the work.
        trace, result = self.play(json.dumps({"final": self.answer["final"]}))
        self.assertTrue(result["state_ok"])
        self.assertFalse(result["complete"])

    def test_bad_format_recovers_and_stuck_stops(self):
        trace, result = self.play("hello", '["x"]')
        self.assertTrue(result["complete"])
        self.assertEqual((result["invalid"], result["first_error"]), (2, 1))
        trace, result = self.play(*["x"]*9)
        self.assertEqual((trace["error"], result["calls"]), ("stuck", 4))

    def test_wrong_report_and_unlinked_read(self):
        order = self.answer["order"]
        read = lambda n: json.dumps(dict(tool="read_file", path=n))
        wrong = json.dumps(dict(tool="report", state=dict.fromkeys(("owner", "batch", "deadline", "dataset", "budget", "room"), "x")))
        trace, result = self.play(*map(read, order[:4]), wrong)
        self.assertEqual((result["first_error"], result["right_reports"], result["complete"]), (5, 3, True))
        trace, result = self.play(*map(read, order[:5]))
        self.assertEqual(result["causes"][0], dict(step=5, cause="missed_checkpoint"))
        self.assertFalse(result["complete"])
        trace, result = self.play(read(order[0]), wrong)
        self.assertEqual((result["first_error"], result["extra_reports"], result["complete"]), (None, 1, True))
        draft = next(p.name for p in (ROOT/self.name).iterdir() if p.name not in order)
        trace, result = self.play(read(order[0]), read(draft), read(order[0]))
        self.assertEqual((result["causes"][0]["cause"], result["repeats"]), ("unlinked_file", 1))

    def test_skipped_last_checkpoint_has_a_cause(self):
        trace, _ = self.play()
        last = max(i for i, e in enumerate(trace["events"]) if e["tool"] == "report")
        del trace["events"][last]
        result = grade(self.answer, trace)
        self.assertEqual((result["complete"], result["causes"][-1]["cause"]), (False, "missed_checkpoint"))

    def test_memory_stop_keeps_the_trace(self):
        class Stop(Script):
            def reply(self, *args):
                if len(self.seen) == 3:
                    raise RuntimeError("memory stop: swap")
                return super().reply(*args)
        trace = run(Stop(), ROOT/self.name, self.answer)
        self.assertEqual((trace["error"], len(trace["events"])), ("memory stop: swap", 3))

    def test_report_may_carry_voided(self):
        read = json.dumps(dict(tool="read_file", path=self.answer["order"][0]))
        state = self.answer["checkpoints"][0]["state"]
        _, result = self.play(read, json.dumps(dict(tool="report", state=state, voided=[])))
        self.assertEqual((result["extra_reports"], result["invalid"]), (1, 0))
        trace, result = self.play(read, json.dumps(dict(tool="report", state=dict(owner="x"))))
        self.assertEqual(result["invalid"], 1)

    def test_report_gives_no_hint(self):
        trace, _ = self.play()
        self.assertEqual({e["output"] for e in trace["events"] if e["tool"] == "report"}, {"已記錄"})

    def test_trim_keeps_newest(self):
        model = Script()
        trace = run(model, ROOT/self.name, self.answer)
        full = model.seen[-1]
        short = trim(full)
        self.assertEqual(len(full), len(short))
        texts = [json.loads(m["content"])["output"] for m in short[2:] if m["role"] == "user"]
        self.assertEqual(sum(t == CLEARED for t in texts), 14)
        self.assertEqual(short[-1], full[-1])
        self.assertEqual(trim(short), short)

    def test_notes_restart_history(self):
        order = self.answer["order"]
        model = Script(*(json.dumps(dict(tool="read_file", path=n)) for n in order[:9]), '{"final":null}')
        trace = run(model, ROOT/self.name, self.answer, "notes")
        self.assertEqual(len(trace["compactions"]), 1)
        after = model.seen[trace["compactions"][0]["turn"]]
        self.assertEqual(len(after), 4)
        self.assertTrue(after[1]["content"].endswith("筆記"))
        self.assertNotIn("下一份要讀的檔名", after[-1]["content"])
        self.assertIn(order[7], after[-1]["content"])

    def test_answers_are_not_mounted(self):
        for name in ANSWERS:
            self.assertFalse([p for p in (ROOT/name).iterdir() if p.suffix != ".txt"])


if __name__ == "__main__":
    unittest.main()
