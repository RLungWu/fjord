"""Separate sustained-load slowdown from context length on one model load.

Usage: python -m scripts.sustained [SECONDS]
load:  the same 8K prompt from scratch plus 128 decoded tokens, back to back.
hot:   other lengths right after, short and long mixed, no pause.
cool:  the 8K prompt again after idle periods.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from fjord.backend import NINE
from fjord.host import Watch, command, doctor, load_guard, memory
from fjord.loop import Own, generate
from scripts.context_limit import build

STATES = {"0": "nominal", "1": "fair", "2": "serious", "3": "critical"}


def thermal():
    """macOS thermal state, readable without root. None when unavailable."""
    return STATES.get(command("osascript", "-l", "JavaScript", "-e",
                              "ObjC.import('Foundation'); $.NSProcessInfo.processInfo.thermalState"))


def main(seconds=600):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    out = Path("results")/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-sustained")
    out.mkdir(parents=True)
    print(out, flush=True)
    initial = thermal()
    watch = Watch(host)
    watch.start()
    model = Own(NINE, False, watch)
    guard = load_guard(host, memory())
    (out/"config.json").write_text(json.dumps(dict(host=host, status="measured", engine="own", load_s=model.load_s,
        seconds=seconds, initial_thermal=initial, **guard), indent=2))
    if guard["halt_reason"]:
        sys.exit(guard["halt_reason"])
    mx = model.mx
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    prompts = {n: list(model.encode(build(model.encode, n, n+1)[0])) for n in (2048, 8192, 16384, 32768)}

    def measure(phase, length):
        prompt, timing, times = prompts[length], {}, []
        begin = time.monotonic()
        for _ in generate(mx, model.model, prompt, set(), 129, timing, watch.check):
            times.append(time.monotonic())
        row = dict(phase=phase, length=length, input_tokens=len(prompt), at=begin-origin, first_s=times[0]-begin,
                   prefill_tps=(len(prompt)-1)/timing["prefill_s"], decode_tps=128/(times[-1]-times[0]),
                   thermal=thermal(), after=memory(), swap_delta_mib=watch.peak_delta_mib)
        with (out/"runs.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(phase, length, *(round(row[k], 2) for k in ("at", "first_s", "prefill_tps", "decode_tps")), row["thermal"],
              row["after"]["pressure"], flush=True)
        if watch.reason or row["thermal"] == "critical":
            sys.exit("halt: "+(watch.reason or "thermal critical"))

    origin = time.monotonic()
    measure("warmup", 2048)
    origin = time.monotonic()
    while time.monotonic()-origin < seconds:
        measure("load", 8192)
    for length in (16384, 2048, 32768, 8192, 2048, 16384):
        measure("hot", length)
    for idle in (60, 120):
        time.sleep(idle)
        measure("cool", 8192)
    print("done", memory())


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
