import json
import tempfile
import unittest
from pathlib import Path
from fjord.agent import CALC_RULES, Mock, RULES, run
from fjord.grading import CASES, grade
from fjord.resume import build_jobs, check_config, load_rows, merge


META = dict(suite="core", calculator="compare", status="simulated", model="mock", greedy=True, thinking="off",
            host=dict(chip="x", ram_bytes="1", python="3", packages={}))
JOBS = build_jobs(["A","calc"],"core")


def trace(job):
    v,case,warm = job
    t = run(Mock(),CASES[case],CALC_RULES if v=="calc" else RULES,calculator=v=="calc")
    return dict(t,case=case,variant=v,warmup=warm,failure=grade(case,t))


class Resume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def session(self, name, jobs, meta=META, edit=lambda rows: None):
        folder = self.root/name
        folder.mkdir()
        (folder/"config.json").write_text(json.dumps(meta))
        rows = [trace(j) for j in jobs]
        edit(rows)
        (folder/"runs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        return folder

    def test_order_matches_original_schedule(self):
        full = build_jobs(["A","calc"],"full")
        self.assertEqual(len(full),194)
        self.assertEqual(full[108:110],[("calc","extra17",False),("A","extra17",False)])

    def test_merge_three_sessions(self):
        # Splits inside a pair as well as between pairs.
        parts = [self.session("a",JOBS[:9]),self.session("b",JOBS[:2]+JOBS[9:16]),
                 self.session("c",JOBS[:2]+JOBS[16:])]
        before = [(p/"runs.jsonl").read_bytes() for p in parts]
        with self.assertRaisesRegex(ValueError,"incomplete"):
            merge(parts[:2],self.root/"partial.jsonl")
        self.assertFalse((self.root/"partial.jsonl").exists())
        target = self.root/"merged.jsonl"
        self.assertEqual(merge(parts,target),30)
        rows = [json.loads(x) for x in target.read_text().splitlines()]
        self.assertEqual([(r["variant"],r["case"],r["warmup"]) for r in rows],JOBS[2:])
        self.assertEqual(rows[7]["origin"],dict(session="b",line=3))
        self.assertEqual(before,[(p/"runs.jsonl").read_bytes() for p in parts])
        with self.assertRaises(FileExistsError):
            merge(parts,target)

    def test_rejects_tampering(self):
        def swap(rows): rows[2],rows[3] = rows[3],rows[2]
        def regrade(rows): rows[4]["failure"] = "schema"
        def stopped(rows): rows[4]["watch_stop"] = "swap"
        def cold(rows): del rows[0]
        for name,edit,error in [("swap",swap,"order"),("regrade",regrade,"grade"),
                                ("stopped",stopped,"memory"),("cold",cold,"warmups")]:
            with self.subTest(name), self.assertRaisesRegex(ValueError,error):
                load_rows([self.session(name,JOBS[:8],edit=edit)],JOBS)

    def test_rejects_config(self):
        folder = self.session("a",JOBS[:4])
        check_config([folder],META)
        for change in (dict(suite="full"),dict(model="other"),dict(host=dict(META["host"],packages={"mlx":"2"}))):
            with self.assertRaises(ValueError):
                check_config([folder],dict(META,**change))


if __name__ == "__main__":
    unittest.main()
