"""Run every full-suite task once per engine on one set of weights.

Usage: python -m scripts.compare_cache VARIANT [BASELINE CANDIDATE[,CANDIDATE] [MODEL [EVERY]]]   (default own cached 9b 1)
EVERY 4 runs every fourth task.
Order alternates by task. Reports token parity per turn and paired task time.
"""
import json
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

from fjord.agent import CALC_RULES, ID_RULES, RULES, run
from fjord.backend import MODELS
from fjord.grading import CASES, grade
from fjord.flash import NINE_FLASH, Flash, load_draft
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Cached, Own, Spec


def main(variant, base="own", new="cached", model="9b", every=1):
    rules, calculator = dict(A=(RULES, False), calc=(CALC_RULES, True), calcid=(ID_RULES, "ids"))[variant]
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    out = Path("results")/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-cache")
    out.mkdir(parents=True)
    print(out, flush=True)
    watch = Watch(host)
    watch.start()
    own = Own(MODELS[model], False, watch)
    guard = load_guard(host, memory())
    (out/"config.json").write_text(json.dumps(dict(host=host, status="measured", variant=variant, model=str(MODELS[model]), engines=[base, *new.split(",")], every=int(every),
                                                   mlx=version("mlx"),
                                                   load_s=own.load_s, **guard), indent=2))
    if guard["halt_reason"]:
        sys.exit(guard["halt_reason"])
    engines = {}
    for name in (base, *new.split(",")):
        cls = dict(own=Own, cached=Cached, spec=Spec, flash=Flash)[name]
        engines[name] = cls.__new__(cls)
        engines[name].__dict__.update(own.__dict__)
        if name == "flash":
            engines[name].draft = load_draft(NINE_FLASH)

    def task(name, case):
        own.mx.reset_peak_memory()
        trace = run(engines[name], CASES[case], rules, calculator=calculator)
        trace.update(failure=grade(case, trace), peak=own.mx.get_peak_memory())
        if watch.reason:
            sys.exit("memory stop: "+watch.reason)
        return trace

    for name in engines:
        task(name, "demo")
    rows = []
    for i, case in enumerate(list(CASES)[::int(every)]):
        turn = i % len(engines)
        order = list(engines)[turn:]+list(engines)[:turn]
        got = {name: task(name, case) for name in order}
        ids = {name: [t["output_ids"] for t in got[name]["turns"]] for name in engines}
        row = dict(case=case, first=order[0], same_ids={n: ids[n] == ids[base] for n in engines if n != base}, **got)
        rows.append(row)
        with (out/"pairs.jsonl").open("a") as f:
            print(json.dumps(row, ensure_ascii=False), file=f)
        print(case, row["same_ids"], *(f"{n}:{got[n]['failure'] or 'PASS'}:{got[n]['seconds']:.2f}s" for n in engines), flush=True)
    bad = {n: [r["case"] for r in rows if not r["same_ids"][n]] for n in rows[0]["same_ids"]}
    print("tasks", len(rows), "different tokens", bad)
    for name in engines:
        print(name, "passed", sum(not r[name]["failure"] for r in rows), "median_s", round(median(r[name]["seconds"] for r in rows), 3),
              "total_s", round(sum(r[name]["seconds"] for r in rows), 2), "peak", max(r[name]["peak"] for r in rows))
    print("memory", memory(), watch.reason, watch.peak_delta_mib)
    return int(any(bad.values()))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
