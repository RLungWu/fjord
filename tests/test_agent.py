import unittest
import time
from pathlib import Path
from fjord.agent import Mock, run
from scripts.score import score


class Agent(unittest.TestCase):
    def test_mock(self):
        for root in ['fixtures','cases/tie','cases/ratio']:
            self.assertTrue(score(next(Path(root).glob('*.csv')),run(Mock(),root)))

    def test_failures(self):
        class Fake:
            def reply(self,*args):
                if not raw:
                    time.sleep(1)
                return raw
        for raw,error in [('bad','json'),('{"tool":"list_files"}','tool_limit'),
                          ('','timeout'),('{"tool":"read_file","path":"../x"}','denied'),
                          ('{"tool":"list_files","ok":true}','denied'),
                          ('{"final":null}',None)]:
            trace = run(Fake(),'fixtures',timeout=.03)
            self.assertEqual(trace['error'],error)
            self.assertFalse(score(Path('fixtures/runs.csv'),trace))

    def test_evidence(self):
        from fjord.grading import grade, CASES
        for case, root in CASES.items():
            trace = run(Mock(),root)
            self.assertIsNone(grade(case,trace))
            trace["events"][-1]["output"] = "stale"
            self.assertEqual(grade(case,trace),"stale_read")
            trace["events"].pop()
            self.assertEqual(grade(case,trace),"missing_read")

    def test_types(self):
        trace = run(Mock(),"fixtures")
        trace["final"]["correct"] = 45.0
        self.assertFalse(score(Path("fixtures/runs.csv"),trace))

    def test_budget(self):
        class Oversize:
            def reply(self,messages,budget,metrics):
                metrics["output_tokens"] = budget+1
                return '{"final":null}'
        self.assertEqual(run(Oversize(),"fixtures")["error"],"token_limit")

    def test_exact_budget_and_six_tools(self):
        class Script:
            def __init__(self):
                self.budgets = []

            def reply(self, messages, budget, metrics):
                self.budgets.append(budget)
                if len(self.budgets) <= 6:
                    metrics["output_tokens"] = 170
                    return '{"tool":"list_files"}'
                metrics["output_tokens"] = 4
                return '{"final":null}'

        model = Script()
        trace = run(model, "fixtures")
        self.assertIsNone(trace["error"])
        self.assertEqual(len(trace["events"]), 6)
        self.assertEqual(model.budgets, [1024,854,684,514,344,174,4])

    def test_signal_cleanup(self):
        import signal
        old = signal.getsignal(signal.SIGALRM)
        trace = run(object(), "fixtures")
        self.assertTrue(trace["error"])
        self.assertEqual(signal.getsignal(signal.SIGALRM), old)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
