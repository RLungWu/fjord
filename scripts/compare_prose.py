"""Decode speed on ordinary writing, where copying from the prompt rarely helps.

Usage: python -m scripts.compare_prose BASELINE CANDIDATE
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from fjord.backend import NINE
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Cached, Own, Spec

TEXT = ("本地語言模型在筆電上執行時，生成每個字都要把全部權重從記憶體讀一遍，所以速度主要受記憶體頻寬限制。"
        "讀取提示則可以一次處理很多字，主要受運算能力限制。無風扇筆電連續運算一段時間後會降速，休息後才恢復。")
PROMPTS = dict(
    explain="請用三段話解釋為什麼天空是藍色的。",
    story="Write a short story about a lighthouse keeper who finds a message in a bottle.",
    code="Write a Python function that merges overlapping intervals, with a docstring and two example calls.",
    rewrite="請把下面這段話改寫得更口語，保留所有重點：\n"+TEXT)


def main(base, new):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    watch = Watch(host)
    watch.start()
    own = Own(NINE, False, watch)
    guard = load_guard(host, memory())
    if guard["halt_reason"]:
        sys.exit(guard["halt_reason"])
    engines = {}
    for name in (base, new):
        cls = dict(own=Own, cached=Cached, spec=Spec)[name]
        engines[name] = cls.__new__(cls)
        engines[name].__dict__.update(own.__dict__)

    def call(name, text, budget):
        metrics, start = {}, time.monotonic()
        getattr(engines[name], "reset", lambda: None)()
        try:
            engines[name].reply([dict(role="user", content=text)], budget, metrics)
        except ValueError as exc:
            if str(exc) != "token_limit":
                raise
        return dict(metrics, seconds=time.monotonic()-start)

    for name in engines:
        call(name, "你好", 16)
    rows = []
    for i, (kind, text) in enumerate(PROMPTS.items()):
        got = {name: call(name, text, 160) for name in (list(engines) if i % 2 else list(engines)[::-1])}
        a, b = got[base], got[new]
        k = next((j for j, (p, q) in enumerate(zip(a["output_ids"], b["output_ids"])) if p != q), None)
        rows.append(dict(kind=kind, diverge_at=k, **got))
        print(kind, "tokens", a["output_tokens"], b["output_tokens"], "diverge at", k,
              "tps", round(a["decode_tps"], 1), round(b["decode_tps"], 1), f"{b['decode_tps']/a['decode_tps']:.2f}x",
              {k: b.get(k) for k in ("passes", "guessed", "accepted")}, flush=True)
    out = Path("results")/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-prose.json")
    out.write_text(json.dumps(dict(host=host, status="measured", engines=[base, new], rows=rows, after=memory(),
                                   watch_stop=watch.reason), ensure_ascii=False, indent=2))
    print(out, memory(), watch.reason)


if __name__ == "__main__":
    main(*sys.argv[1:])
