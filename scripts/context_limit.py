"""Climb context lengths on one model load until memory protection stops the run.

Usage: python -m scripts.context_limit [MAX_TOKENS]
Each trial: a cold prompt asking for a code near the start, a fixed 64-token decode at that
depth, then a follow-up turn on cached state asking for a code in the middle.
Wrong answers are recorded and do not stop the climb. Memory guards do.
"""
import json
import random
import resource
import sys
import time
from datetime import datetime
from pathlib import Path

from fjord.backend import NINE
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Cached, generate, restore

LEVELS = [(2048, 3), (4096, 3), (8192, 3), (16384, 3), (32768, 1), (65536, 1), (131072, 1)]
ASK = "\n請問{}的通關密語是什麼？只回答密語本身，不要解說。"


def build(encode, target, seed):
    """Seeded log lines with one code 5% in and one halfway. Longest prompt not above target."""
    rng = random.Random(seed)
    code = lambda: "".join(rng.choice("BCDFGHJKLMNPQRSTVWXZ") for _ in range(3))+str(rng.randrange(100, 1000))
    codes = dict(北倉=code(), 南倉=code())
    lines = [f"{i:05d} node={rng.randrange(100)} status={rng.choice(['ok','retry','idle'])} value={rng.randrange(10000)}"
             for i in range(target//8)]

    def prompt(n):
        body = lines[:n]
        body.insert(n//2, f"南倉的通關密語是 {codes['南倉']}。")
        body.insert(n//20, f"北倉的通關密語是 {codes['北倉']}。")
        return [dict(role="user", content="以下是系統紀錄。\n"+"\n".join(body)+ASK.format("北倉"))]
    low, high = 0, len(lines)
    while low < high:
        mid = (low+high+1)//2
        if len(encode(prompt(mid))) <= target:
            low = mid
        else:
            high = mid-1
    return prompt(low), codes


def trial(model, target, seed, marks):
    mx = model.mx
    messages, codes = build(model.encode, target, seed)
    row = dict(target=target, seed=seed, before=memory(), codes=codes)
    mx.reset_peak_memory()
    model.reset()
    try:
        for name, place in (("cold", "北倉"), ("followup", "南倉")):
            metrics = row[name] = {}
            marks.clear()
            start = time.monotonic()
            try:
                answer = model.reply(messages, 32, metrics)
            except ValueError as exc:
                answer = str(exc)
            metrics.update(seconds=time.monotonic()-start, answer=answer, passed=answer.strip() == codes[place])
            if name == "cold":
                # Gaps between guard checks during prefill are the per-chunk times.
                metrics["chunk_s"] = [b-a for a, b in zip(marks, marks[1:])][:(metrics["input_tokens"]-1)//2048]
                ids, state, saved = model.saved
                restore(state, saved)
                times = []
                for _ in generate(mx, model.model, model.encode(messages), set(), 65, {}, model.watch.check,
                                  state=state, done=len(ids), mark=len(ids)):
                    times.append(time.monotonic())
                row["decode_tps"] = 64/(times[-1]-times[0])
                messages = messages+[dict(role="assistant", content=answer), dict(role="user", content=ASK.format("南倉").strip())]
        row["kv_bytes"] = sum(c.nbytes for c in model.saved[1] if hasattr(c, "offset"))
        row["error"] = None
    except RuntimeError as exc:
        row["error"] = str(exc)
    row.update(after=memory(), mlx_peak_bytes=mx.get_peak_memory(), mlx_active_bytes=mx.get_active_memory(),
               rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               peak_swap_delta_mib=model.watch.peak_delta_mib, watch_stop=model.watch.reason)
    return row


def main(limit=131072):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    out = Path("results")/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-context")
    out.mkdir(parents=True)
    print(out, flush=True)
    watch = Watch(host)
    watch.start()
    model = Cached(NINE, False, watch)
    guard = load_guard(host, memory())
    info = model.mx.device_info()
    (out/"config.json").write_text(json.dumps(dict(host=host, status="measured", engine="cached", load_s=model.load_s,
        recommended_bytes=info["max_recommended_working_set_size"], levels=LEVELS, limit=limit, **guard), indent=2))
    if guard["halt_reason"]:
        sys.exit(guard["halt_reason"])
    marks, inner = [], watch.check

    def check():
        marks.append(time.monotonic())
        inner()
    watch.check = check
    trial(model, 512, 0, marks)
    for target, repeats in LEVELS:
        if target > limit:
            break
        for seed in range(1, repeats+1):
            row = trial(model, target, target+seed, marks)
            with (out/"runs.jsonl").open("a") as f:
                print(json.dumps(row, ensure_ascii=False), file=f)
            c, f = row["cold"], row.get("followup", {})
            print(target, c.get("input_tokens"), "cold", c.get("passed"), c.get("first_s"), "tps", row.get("decode_tps"),
                  "next", f.get("passed"), f.get("first_s"), "peak", row["mlx_peak_bytes"], row["after"], row["error"], flush=True)
            if row["error"] or watch.reason or row["after"]["pressure"] == "critical":
                print("halt", row["error"] or watch.reason)
                return 1
    print("done", memory())
    return 0


if __name__ == "__main__":
    sys.exit(main(*map(int, sys.argv[1:])))
