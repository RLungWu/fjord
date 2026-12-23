import json
import unittest
from fjord.tools import calculate
from fjord.agent import run
from fjord.grading import CASES,grade


class Calculator(unittest.TestCase):
    def test_inputs(self):
        for pairs in ([],[[2,0]],[[True,2]],[[1,-1]],[[1,2]]*17,["2/3"],[[2.0,3]]):
            self.assertFalse(calculate(dict(tool="calculator",pairs=pairs))["ok"])
        self.assertFalse(calculate(dict(tool="calculator",pairs=[[1,2]],ok=True))["ok"])
        self.assertEqual(calculate(dict(tool="calculator",pairs=[[1,3],[2,4]]))["output"],
                         ["33.33333333%","50.00000000%"])

    def test_optional(self):
        class Script:
            def reply(self,messages,budget,metrics):
                return json.dumps([dict(tool="list_files"),dict(tool="read_file",path="runs.csv"),
                  dict(tool="calculator",pairs=[[45,50],[90,100]]),
                  dict(final=dict(id="r03",correct=45,total=50,source="runs.csv"))][(len(messages)-2)//2])
        self.assertEqual(run(Script(),CASES["demo"])["error"],"denied")
        trace=run(Script(),CASES["demo"],calculator=True)
        self.assertIsNone(grade("demo",trace))
        self.assertEqual(trace["events"][2]["output"],["90.00000000%"]*2)

    def test_pairs(self):
        from fjord.agent import Mock
        from fjord.paired import analyze
        trace = run(Mock(),CASES["demo"])
        trace.update(case="demo",warmup=False,variant="A",failure=None)
        augmented = dict(trace,variant="calc",final=dict(trace["final"],id="r04"),failure="wrong_answer",
                         events=trace["events"]+[calculate(dict(tool="calculator",pairs=[[80,100],[90,100],[45,50]]))])
        stats,_ = analyze([trace,augmented,trace])
        self.assertEqual(stats["paired"],{"lost":1})
        self.assertEqual(stats["unpaired"],1)
        self.assertEqual(stats["calc"]["exactly_read_done_pairs"],1)
        augmented["events"][-1]["output"] = []
        with self.assertRaises(ValueError):
            analyze([trace,augmented])
