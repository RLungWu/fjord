"""Continue an interrupted bench: verify old sessions, then merge without touching them."""
import json
import sys
from pathlib import Path

from .grading import CASES, CORE, grade
from .paired import calls
from .tools import recompute

BEFORE_LOAD = ("suite", "calculator", "status", "model", "greedy", "thinking",
               "cache_limit_mib", "runtime_quantization")
ARMS = {"compare": ["A", "calc"], "compare-ids": ["calc", "calcid"]}
AFTER_LOAD = ("template", "quantization")
HOST = ("chip", "ram_bytes", "python", "packages")


def build_jobs(variants, suite):
    """Warmups first, then three rounds. Parity runs over the whole list, so never slice CASES."""
    jobs = [(v, "demo", True) for v in variants]
    for i, case in enumerate(list(CASES if suite == "full" else CORE)*3):
        for v in (variants[::-1] if i % 2 else variants):
            jobs.append((v, case, False))
    return jobs


def key(row):
    return row["variant"], row["case"], row["warmup"]


def same(old, new, fields, where):
    for field in fields:
        if field not in old or old[field] != new.get(field):
            raise ValueError(f"{where}: {field} differs")


def check_config(folders, meta, after_load=False):
    for folder in folders:
        old = json.loads((Path(folder)/"config.json").read_text())
        if after_load:
            same(old, meta, AFTER_LOAD, folder)
            continue
        fields = BEFORE_LOAD if meta["status"] == "measured" else BEFORE_LOAD[:6]
        same(old, meta, fields, folder)
        # Sessions recorded before the engine option all used MLX-LM.
        if old.get("engine", "mlx-lm") != meta.get("engine", "mlx-lm"):
            raise ValueError(f"{folder}: engine differs")
        same(old["host"], meta["host"], HOST, folder)


def load_rows(folders, jobs):
    """Return (formal rows tagged with origin, warmup rows). Raise on any mismatch."""
    warm = [j for j in jobs if j[2]]
    formal = [j for j in jobs if not j[2]]
    done, warmups = [], []
    for folder in folders:
        lines = (Path(folder)/"runs.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        if [key(r) for r in rows[:len(warm)]] != warm:
            raise ValueError(f"{folder}: warmups differ")
        for number, row in enumerate(rows, 1):
            if row.get("watch_stop"):
                raise ValueError(f"{folder}:{number}: memory stop")
            if grade(row["case"], row) != row["failure"]:
                raise ValueError(f"{folder}:{number}: grade mismatch")
            for e in calls(row):
                if e["ok"] and e != recompute(e):
                    raise ValueError(f"{folder}:{number}: calculator output mismatch")
            if number <= len(warm):
                warmups.append(row)
                continue
            if len(done) >= len(formal) or key(row) != formal[len(done)]:
                raise ValueError(f"{folder}:{number}: job order differs")
            done.append(dict(row, origin=dict(session=Path(folder).name, line=number)))
    return done, warmups


def prompt_tokens(rows):
    """First-turn prompt length per variant. The initial prompt does not depend on the case."""
    sizes = {}
    for row in rows:
        size = row["turns"][0]["input_tokens"]
        if sizes.setdefault(row["variant"], size) != size:
            raise ValueError("prompt length differs")
    return sizes


def merge(folders, target):
    """Write formal rows of all sessions to a new file. Refuses incomplete data or overwriting."""
    config = json.loads((Path(folders[0])/"config.json").read_text())
    for folder in folders[1:]:
        other = json.loads((Path(folder)/"config.json").read_text())
        check_config(folders[:1], other)
        if other["status"] == "measured":
            check_config(folders[:1], other, after_load=True)
    if config["calculator"] not in ARMS:
        raise ValueError("merge supports calculator comparisons only")
    jobs = build_jobs(ARMS[config["calculator"]], config["suite"])
    rows, warmups = load_rows(folders, jobs)
    prompt_tokens(rows+warmups)
    expected = sum(not j[2] for j in jobs)
    if len(rows) != expected:
        raise ValueError(f"incomplete: {len(rows)}/{expected}")
    with Path(target).open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    return len(rows)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: python -m fjord.resume TARGET.jsonl SESSION [SESSION ...]")
    print(merge(sys.argv[2:], sys.argv[1]))
