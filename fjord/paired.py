"""Summarize optional-tool adoption and matched outcomes from trusted runner JSONL."""
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .grading import grade
from .tools import recompute


def calls(row):
    return [e for e in row["events"] if e["tool"] == "calculator"]


def exact_inputs(row):
    # Compare multisets, preserving duplicate ratios and ignoring order.
    rows = {e["path"]: e["output"] for e in row["events"]
            if e["ok"] and e["tool"]=="read_file" and e["path"].endswith(".csv")}
    labelled = any("rows" in e for e in calls(row))
    expected = Counter(((r["id"],) if labelled else ())+(int(r["correct"]),int(r["total"])) for text in rows.values()
                       for r in csv.DictReader(io.StringIO(text)) if r["status"]=="done")
    actual = Counter(tuple(pair) for e in calls(row) if e["ok"] for pair in e.get("rows",e.get("pairs")))
    return bool(actual) and expected == actual


def arms(rows):
    """Baseline first. The two supported designs are A/calc and calc/calcid."""
    return ("calc","calcid") if any(r["variant"]=="calcid" for r in rows) else ("A","calc")


def analyze(rows):
    rows = list(rows)
    first, second = arms(rows)
    by_case = defaultdict(lambda: {first: [], second: []})
    for row in rows:
        if row["warmup"]:
            continue
        if grade(row["case"],row) != row["failure"]:
            raise ValueError("grade mismatch")
        for e in calls(row):
            if e["ok"] and e != recompute(e):
                raise ValueError("calculator output mismatch")
        by_case[row["case"]][row["variant"]].append(row)
    matched = {first: [], second: []}
    flips = Counter()
    lines = [f"|題目|{first} 答對|{second} 答對|{second} 主動使用|配對次數|","|---|---:|---:|---:|---:|"]
    for name, groups in by_case.items():
        pairs = list(zip(groups[first],groups[second]))
        for a,b in pairs:
            matched[first].append(a)
            matched[second].append(b)
            flips[("both_pass","lost","gained","both_fail")[2*bool(a["failure"])+bool(b["failure"])]] += 1
        base = sum(not a["failure"] for a,b in pairs)
        calc = sum(not b["failure"] for a,b in pairs)
        used = sum(bool(calls(b)) for a,b in pairs)
        lines.append(f"|{name}|{base}|{calc}|{used}|{len(pairs)}|")
    stats = {"paired":dict(flips),"unpaired":sum(abs(len(g[first])-len(g[second])) for g in by_case.values())}
    for arm, group in matched.items():
        if not group:
            continue
        attempts = [e for r in group for e in calls(r)]
        used = [r for r in group if calls(r)]
        exact = [r for r in used if exact_inputs(r)]
        times = [t["tool_s"] for r in group for t in r["turns"] if "tool_s" in t]
        calc_times = [t["tool_s"] for r in group for t,e in zip(r["turns"],r["events"])
                      if e["tool"]=="calculator" and "tool_s" in t]
        stats[arm] = dict(n=len(group),passed=sum(not r["failure"] for r in group),
                          used=len(used),used_pass=sum(not r["failure"] for r in used),
                          attempts=len(attempts),ok=sum(e["ok"] for e in attempts),
                          exactly_read_done_pairs=len(exact),
                          exact_pass=sum(not r["failure"] for r in exact),
                          median_s=round(median(r["seconds"] for r in group),3),
                          total_s=round(sum(r["seconds"] for r in group),3),
                          calculator_median_ms=round(median(calc_times)*1000,4) if calc_times else None,
                          calculator_total_ms=round(sum(calc_times)*1000,4) if calc_times else None,
                          tool_ms=round(sum(times)*1000,3) if times else None,
                          errors=dict(Counter(r["failure"] for r in group if r["failure"])))
    return stats, lines


if __name__ == "__main__":
    stats, lines = analyze(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))
    print("# Calculator 配對結果\n")
    print("\n".join(lines))
    print("\n每題按輪次配對，排除暖機與未配對項。工具時間合計包含列檔、讀檔與計算，不含模型生成。\n")
    print("```json\n"+json.dumps(stats,indent=2)+"\n```")
