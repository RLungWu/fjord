import json
import unittest
from fjord.agent import CALC_RULES, ID_RULES, RULES, run
from fjord.grading import CASES, grade
from fjord.paired import analyze, exact_inputs
from fjord.tools import calculate, calculate_ids, recompute


class Script:
    def __init__(self, call, final="r03"):
        self.steps = [dict(tool="list_files"),dict(tool="read_file",path="runs.csv"),call,
                      dict(final=dict(id=final,correct=45,total=50,source="runs.csv"))]

    def reply(self, messages, budget, metrics):
        return json.dumps(self.steps[(len(messages)-2)//2])


ROWS = [["r01",80,100],["r03",45,50],["r04",90,100]]


class Ids(unittest.TestCase):
    def test_inputs(self):
        for rows in ([],None,[["a",2,0]],[["a",True,2]],[["",1,2]],[[1,1,2]],[["a\n",1,2]],
                     [["a"*65,1,2]],[["a",1]],[["a",1,2]]*17,[["a",2.0,3]]):
            self.assertFalse(calculate_ids(dict(tool="calculator",rows=rows))["ok"])
        self.assertFalse(calculate_ids(dict(tool="calculator",rows=ROWS,ok=True))["ok"])
        event = calculate_ids(dict(tool="calculator",rows=[["b",1,3],["a",2,4]]))
        self.assertEqual(event["output"],[["b","33.33333333%"],["a","50.00000000%"]])
        self.assertEqual(recompute(event),event)
        plain = calculate(dict(tool="calculator",pairs=[[1,3]]))
        self.assertEqual(recompute(plain),plain)

    def test_formats_do_not_mix(self):
        rows = dict(tool="calculator",rows=ROWS)
        pairs = dict(tool="calculator",pairs=[[45,50]])
        self.assertIsNone(grade("demo",run(Script(rows),CASES["demo"],calculator="ids")))
        self.assertEqual(run(Script(pairs),CASES["demo"],calculator="ids")["error"],"denied")
        self.assertEqual(run(Script(rows),CASES["demo"],calculator=True)["error"],"denied")
        self.assertEqual(run(Script(rows),CASES["demo"])["error"],"denied")

    def test_paired_checks_labels(self):
        def row(variant,call,mode,final="r03"):
            t = run(Script(call,final),CASES["demo"],calculator=mode)
            return dict(t,case="demo",warmup=False,variant=variant,failure=grade("demo",t))
        base = row("calc",dict(tool="calculator",pairs=[r[1:] for r in ROWS]),True,"r04")
        ids = row("calcid",dict(tool="calculator",rows=ROWS),"ids")
        stats,_ = analyze(iter([base,ids]))
        self.assertEqual(stats["paired"],{"gained":1})
        self.assertEqual(stats["calcid"]["exactly_read_done_pairs"],1)
        swapped = [["r03",80,100],["r01",45,50],ROWS[2]]
        self.assertFalse(exact_inputs(row("calcid",dict(tool="calculator",rows=swapped),"ids")))

    def test_prompts_share_baseline(self):
        self.assertTrue(CALC_RULES.startswith(RULES) and ID_RULES.startswith(RULES))
        example = json.loads(ID_RULES[ID_RULES.index('{"tool":"calculator"'):].split("。")[0])
        self.assertTrue(calculate_ids(example)["ok"])


if __name__ == "__main__":
    unittest.main()
