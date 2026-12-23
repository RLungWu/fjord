"""Grade a trusted runner trace for one nonempty CSV fixture."""
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

def score(path, trace):
    with path.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "done"]
    row = min(rows, key=lambda r: (-Fraction(int(r["correct"]), int(r["total"])), r["id"]))
    expected = dict(id=row["id"], correct=int(row["correct"]), total=int(row["total"]), source=path.name)
    listed = read = False
    events = trace["events"]
    if len(events) > 6:
        return False
    # Legacy examples contain only names. Runner records include actual payloads.
    strict = "turns" in trace or any("output" in e for e in events)
    for event in events:
        if event.get("ok") is not True:
            continue
        if event["tool"] == "list_files":
            listed = not strict or path.name in event.get("output", [])
        if listed and event["tool"] == "read_file" and event.get("path") == path.name:
            read = not strict or event.get("output") == path.read_bytes().decode("utf-8")
    final = trace["final"]
    return (read and isinstance(final, dict) and final == expected
            and type(final["correct"]) is int and type(final["total"]) is int)

if __name__ == "__main__":
    try:
        passed = score(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
    except (csv.Error, ZeroDivisionError, ValueError, KeyError, TypeError, AttributeError, IndexError, OSError) as exc:
        print(f"Invalid fixture or trace: {exc}", file=sys.stderr)
        sys.exit(2)
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)
