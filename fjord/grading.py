from pathlib import Path
import csv
import io
from fractions import Fraction
from .tools import Shelf

ROOT = Path(__file__).resolve().parents[1]
CASES = {"demo": ROOT/"fixtures", **{n:ROOT/"cases"/n for n in ("tie","ratio","multi","empty")}}


CORE = tuple(CASES)
CASES.update({f"extra{i:02}": ROOT/"cases"/f"extra{i:02}" for i in range(1,28)})


def grade(case, trace):
    if len(trace["events"]) > 6:
        return "tool_limit"
    if trace["error"]:
        return trace["error"]
    events = trace["events"]
    if not events or events[0]["tool"] != "list_files" or not events[0]["ok"]:
        return "missing_list"
    files = {n for n in events[0]["output"] if n.endswith(".csv")}
    reads = {e["path"] for e in events[1:] if e["ok"] and e["tool"] == "read_file"}
    if not files or not files <= reads:
        return "missing_read"
    with Shelf(CASES[case]) as shelf:
        current = shelf.execute({"tool":"list_files"})
        if current != events[0]:
            return "stale_list"
        for e in events[1:]:
            if e["tool"]=="read_file" and shelf.read(e["path"]) != e.get("output"):
                return "stale_read"
    final = trace["final"]
    candidates = []
    with Shelf(CASES[case]) as shelf:
        for name in sorted(files):
            for row in csv.DictReader(io.StringIO(shelf.read(name))):
                if row["status"] == "done":
                    candidates.append(dict(id=row["id"],correct=int(row["correct"]),
                                           total=int(row["total"]),source=name))
    if not candidates:
        return None if final is None else "wrong_answer"
    if not isinstance(final,dict) or any(type(final.get(k)) is not int for k in ("correct","total")):
        return "schema"
    best = min(candidates, key=lambda r: (-Fraction(r["correct"],r["total"]),r["id"]))
    return None if final == best else "wrong_answer"
