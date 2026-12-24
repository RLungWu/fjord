"""Run long tasks on one model with the cached engine, one model load per process.

Usage: python -m scripts.run_long MODEL SET POLICY[,POLICY] [--calls 10,20,40] [--out DIR]
MODEL is 9b or 35b, SET is dev or formal. An existing --out DIR is continued, finished tasks
are skipped and the model, set and hashes must match. The formal set runs only if every task and code hash matches cases/long/frozen.json.
"""
import argparse
import hashlib
import json
import resource
import sys
import time
from datetime import datetime
from pathlib import Path

from fjord.backend import MODELS
from fjord.host import Watch, doctor, load_guard, memory
from fjord.long import POLICIES, grade, run

ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT/"cases"/"long"
FROZEN = LONG/"frozen.json"
CODE = ("fjord/long.py", "fjord/tools.py", "fjord/loop.py", "fjord/backend.py", "scripts/run_long.py", "scripts/build_long.py")


def hashes():
    """Task files are folded into one digest, code files are listed one by one."""
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    tasks = hashlib.sha256()
    for p in sorted([*LONG.glob("formal*/*.txt"), LONG/"formal.json"]):
        tasks.update(f"{p.relative_to(LONG)} {digest(p)}\n".encode())
    return dict(tasks=tasks.hexdigest(), **{name: digest(ROOT/name) for name in CODE})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("group", choices=["dev", "formal"])
    parser.add_argument("policies")
    parser.add_argument("--calls", default="10,20,40")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    policies = args.policies.split(",")
    if not set(policies) <= set(POLICIES):
        parser.error("unknown policy")
    if args.group == "formal" and (not FROZEN.is_file() or json.loads(FROZEN.read_text())["sha256"] != hashes()):
        sys.exit("formal tasks or code differ from frozen.json")
    answers = json.loads((LONG/f"{args.group}.json").read_text())
    sizes = [int(x) for x in args.calls.split(",")]
    jobs = [(p, name) for p in policies for name, a in answers.items() if a["calls"] in sizes]
    out = args.out or ROOT/"results"/(datetime.now().strftime("%Y%m%d-%H%M%S")+f"-long-{args.model}-{args.group}")
    out.mkdir(parents=True, exist_ok=True)
    print(out, flush=True)
    rows = out/"runs.jsonl"
    done = {(r["policy"], r["task"]) for r in map(json.loads, rows.open())} if rows.is_file() else set()
    log = out/"sessions.jsonl"
    for old in map(json.loads, log.open()) if log.is_file() else ():
        if (old["model"], old["group"], old["sha256"]) != (str(MODELS[args.model]), args.group, hashes()):
            sys.exit("cannot continue: model, set or hashes differ")
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    watch = Watch(host)
    watch.start()
    from fjord.loop import Cached
    model = Cached(MODELS[args.model], False, watch)
    guard = load_guard(host, memory())
    with log.open("a") as f:
        print(json.dumps(dict(host=host, status="measured", group=args.group, model=str(MODELS[args.model]), engine="cached", load_s=model.load_s,
                              quantization=model.quantization, sha256=hashes(), jobs=jobs, **guard)), file=f)
    print("loaded", round(model.load_s, 2), guard["after_load"], "active bytes", model.mx.get_active_memory(), flush=True)
    if guard["halt_reason"] or watch.reason:
        sys.exit("load stop: "+str(guard["halt_reason"] or watch.reason))
    # Unscored dev task, so the first scored task does not start on a cold machine.
    warm = json.loads((LONG/"dev.json").read_text())["dev-20-9002"]
    if args.group == "formal":
        print("warmup", round(run(model, LONG/"dev-20-9002", warm)["seconds"], 1), flush=True)
    for policy, name in jobs:
        if (policy, name) in done:
            continue
        model.mx.reset_peak_memory()
        before, wall = memory(), time.time()
        trace = run(model, LONG/name, answers[name], policy)
        if watch.reason:
            (out/"halt.txt").write_text(watch.reason)
            with (out/"halted.jsonl").open("a") as f:
                print(json.dumps(dict(model=args.model, task=name, **trace), ensure_ascii=False), file=f)
            sys.exit("memory stop: "+watch.reason)
        result, after = grade(answers[name], trace), memory()
        # The monotonic clock stops while the Mac sleeps, the wall clock does not.
        trace.update(slept_s=round(time.time()-wall-trace["seconds"], 1), model=args.model, task=name, status="measured", grade=result, before=before, after=after,
                     swap_delta_mib=after["swap_mib"]-before["swap_mib"], session_peak_swap_mib=watch.peak_delta_mib, mlx_peak_bytes=model.mx.get_peak_memory(),
                     rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with rows.open("a") as f:
            print(json.dumps(trace, ensure_ascii=False), file=f)
        print(policy, name, "PASS" if result["complete"] else "FAIL", f"{trace['seconds']:.1f}s calls {result['calls']}/{result['needed']}",
              f"first_error {result['first_error']} reports {result['right_reports']}/{result['checkpoints']}",
              f"invalid {result['invalid']} repeats {result['repeats']} extra {result['extra_reports']}", trace["error"] or "", flush=True)


if __name__ == "__main__":
    main()
