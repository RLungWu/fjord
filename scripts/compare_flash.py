"""Plain decoding against DFlash block drafting on the 9B, one model load.

Usage: PYTHON -m scripts.compare_flash [BLOCK [DRAFT_BITS [TOKENS]]]   (default 16 4 160, bits 0 keeps bfloat16)
Reports tokens per round, decode speed, and where greedy output first differs.
"""
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from fjord.agent import QUERY, RULES
from fjord.backend import NINE
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Own
from scripts.compare_prose import PROMPTS

ROOT = Path(__file__).resolve().parents[1]
CSV = {p.name: p.read_text() for p in sorted((ROOT/"cases"/"multi").glob("*.csv"))}
user = lambda text: [dict(role="user", content=text)]
CASES = {**{k: (user(v), False) for k, v in PROMPTS.items()},
         "math": (user("A train leaves at 9:40 and travels 210 km at 84 km/h, then waits 25 minutes, then travels 96 km "
                       "at 64 km/h. When does it arrive? Show each step."), False),
         "math_think": (user("How many positive integers below 500 are divisible by 6 or 10 but not by 4?"), True),
         "json": (user("把以下 CSV 全部轉成 JSON 陣列，每列一個物件，加上 percent 欄位並四捨五入到小數兩位，只輸出 JSON。\n"
                       + "\n".join(CSV.values())), False),
         "tool": ([dict(role="system", content=RULES), dict(role="user", content=QUERY)], False)}


def main(block=16, bits=4, budget=160):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    watch = Watch(host)
    watch.start()
    own = Own(NINE, False, watch)
    from fjord.flash import NINE_FLASH, Flash, load_draft
    flash = Flash.__new__(Flash)
    flash.__dict__.update(own.__dict__)
    flash.draft, flash.block = load_draft(NINE_FLASH, bits), block
    guard = load_guard(host, memory())
    if guard["halt_reason"] or watch.reason:
        sys.exit("load stop: "+str(guard["halt_reason"] or watch.reason))
    engines = dict(own=own, flash=flash)

    def call(name, messages, thinking, budget):
        engine, metrics = engines[name], {}
        engine.thinking = thinking
        own.mx.reset_peak_memory()
        start = time.monotonic()
        try:
            engine.reply(messages, budget, metrics)
        except ValueError as exc:
            if str(exc) not in ("token_limit", "missing_think_end"):
                raise
        return dict(metrics, seconds=time.monotonic()-start, peak=own.mx.get_peak_memory())
    for name in engines:
        call(name, user("你好"), False, 24)
    rows, total = [], dict(own=[0, 0.0], flash=[0, 0.0])
    for i, (kind, (messages, thinking)) in enumerate(CASES.items()):
        got = {n: call(n, messages, thinking, budget) for n in (list(engines) if i % 2 else list(engines)[::-1])}
        a, b = got["own"], got["flash"]
        differ = next((j for j, (p, q) in enumerate(zip(a["output_ids"], b["output_ids"])) if p != q), None)
        rows.append(dict(kind=kind, diverge_at=differ, **got))
        for n, r in got.items():
            if r["decode_tps"]:
                total[n][0] += r["output_tokens"]-1
                total[n][1] += (r["output_tokens"]-1)/r["decode_tps"]
        print(f"{kind:10} tokens {a['output_tokens']}/{b['output_tokens']} differ at {differ} | tok/s {a['decode_tps'] or 0:.1f} -> "
              f"{b['decode_tps'] or 0:.1f} = {(b['decode_tps'] or 0)/(a['decode_tps'] or 1):.2f}x | accepted/round "
              f"{b['accepted']/max(b['rounds'], 1):.2f} | first token {a['first_s']:.2f} -> {b['first_s']:.2f} s", flush=True)
    accepts = [x for r in rows for x in r["flash"]["accepts"]]
    speed = {n: t/s for n, (t, s) in total.items()}
    print("all tok/s", {n: round(v, 1) for n, v in speed.items()}, f"{speed['flash']/speed['own']:.2f}x", "accepted/round",
          round(sum(accepts)/len(accepts), 2), "histogram", sorted(Counter(accepts).items()), "peak GB", round(max(r["flash"]["peak"] for r in rows)/1e9, 2))
    out = ROOT/"results"/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-flash.json")
    out.write_text(json.dumps(dict(host=host, status="measured", block=block, draft_bits=bits, rows=rows, after=memory(),
                                   watch_stop=watch.reason, peak_swap_delta_mib=watch.peak_delta_mib), ensure_ascii=False, indent=1))
    print(out, memory(), watch.reason)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
