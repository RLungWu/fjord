"""Is a different token under DFlash a near tie? Rescore the split point without any drafting.

Usage: PYTHON -m scripts.flash_margin RESULT.json
Feeds the shared output one token at a time, then again in blocks of 16, and prints the score gap
between the two candidate tokens (plain minus flash) for each. No draft and no rewind involved.
"""
import json
import sys

import mlx.core as mx

from fjord.backend import NINE
from fjord.host import Watch, doctor
from fjord.loop import Own, new_state
from scripts.compare_flash import CASES


def main(path):
    host = doctor()
    if host["pressure"] != "normal":
        sys.exit("preload memory check")
    watch = Watch(host)
    watch.start()
    own = Own(NINE, False, watch)
    for row in json.load(open(path))["rows"]:
        k = row["diverge_at"]
        if k is None:
            continue
        messages, own.thinking = CASES[row["kind"]]
        prompt = list(own.encode(messages))
        a, b = row["own"]["output_ids"], row["flash"]["output_ids"]
        gaps = {}
        for width in (1, 2, 8, 16):
            state, shared = new_state(own.model), a[:k]
            logits = None
            own.model(mx.array([prompt[:-1]]), cache=state)
            mx.eval([c.state for c in state])
            logits = own.model(mx.array([prompt[-1:]]), cache=state)
            for i in range(0, k, width):
                watch.check()
                logits = own.model(mx.array([shared[i:i+width]]), cache=state)
                mx.eval(logits, [c.state for c in state])
            last = logits[0, -1].astype(mx.float32)
            top = mx.argsort(-last)[:2].tolist()
            gaps[width] = (round((last[a[k]]-last[b[k]]).item(), 3), set(top) == {a[k], b[k]})
        print(row["kind"], "at", k, repr(own.decode([a[k]])), "vs", repr(own.decode([b[k]])), "gap by width (are they top 2)", gaps, flush=True)
        if row["kind"] == "json":
            print(" plain:", own.decode(a)[:420].replace("\n", " "), "\n flash:", own.decode(b)[:420].replace("\n", " "))


if __name__ == "__main__":
    main(*sys.argv[1:])
