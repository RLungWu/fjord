"""Replay benchmark grades and summarize the distance to the expected result."""
import csv
import json
import io
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from .grading import CASES, grade
from .tools import Shelf


def gap(case, answer):
    """Percentage points below best, only for a real, completed row."""
    if not isinstance(answer, dict):
        return None
    ratios = {}
    with Shelf(CASES[case]) as shelf:
        for name in shelf.execute({"tool":"list_files"})["output"]:
            if name.endswith(".csv"):
                for row in csv.DictReader(shelf.read(name).splitlines()):
                    if row["status"] == "done":
                        n, d = int(row["correct"]), int(row["total"])
                        ratios[name,row["id"],n,d] = Fraction(n,d)
    key = tuple(answer.get(k) for k in ("source","id","correct","total"))
    if any(type(x) is not t for x,t in zip(key,(str,str,int,int))) or key not in ratios:
        return None
    return float(100*(max(ratios.values())-ratios[key]))


def replay_ranking(trace):
    """Hypothetical deterministic finalizer. Never write to the input trace."""
    if not complete(trace) or trace["error"]:
        return False
    rows = []
    for event in trace["events"]:
        if event["ok"] and event["tool"] == "read_file" and event["path"].endswith(".csv"):
            for row in csv.DictReader(io.StringIO(event["output"])):
                if row["status"] == "done":
                    rows.append(dict(id=row["id"], source=event["path"],
                                     correct=int(row["correct"]), total=int(row["total"])))
    best = min(rows, default=None,
               key=lambda r: (-Fraction(r["correct"], r["total"]), r["id"]))
    return grade(trace["case"], dict(trace, final=best)) is None


def summarize(rows):
    events = [e for r in rows for e in r["events"]]
    times = [r["seconds"] for r in rows]
    totals = [sum(t["output_tokens"] for t in r["turns"]) for r in rows
              if all(t.get("output_tokens") is not None for t in r["turns"])]
    return dict(tasks=len(rows), passed=sum(not r["failure"] for r in rows),
                failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
                calls=len(events), executed=sum(e["ok"] for e in events),
                all_csv=sum(complete(r) for r in rows),
                simulated_ranking_passes=sum(replay_ranking(r) for r in rows),
                median_seconds=round(median(times),3),
                median_generated=median(totals) if len(totals)==len(rows) else None,
                gap_pp=[gap(r["case"],r["final"]) for r in rows if r["failure"]])


def complete(row):
    events = [e for e in row["events"] if e["ok"]]
    if not events or events[0]["tool"] != "list_files":
        return False
    required = {name for name in events[0]["output"] if name.endswith(".csv")}
    return bool(required) and required <= {e.get("path") for e in events[1:]}


def replay(path):
    rows = [r for r in map(json.loads,Path(path).read_text().splitlines()) if not r["warmup"]]
    for r in rows:
        if grade(r["case"],r) != r["failure"]:
            raise ValueError("grade changed: "+r["case"])
    result = {}
    for variant in sorted({r["variant"] for r in rows}):
        group = [r for r in rows if r["variant"] == variant]
        result[variant] = {"total":summarize(group)}
        for case in CASES:
            subset = [r for r in group if r["case"]==case]
            if subset:
                result[variant][case] = summarize(subset)
    return result


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1]),indent=2))
