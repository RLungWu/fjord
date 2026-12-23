"""Score both tokens at each prose divergence under different pass widths, without speculation.

Usage: python -m scripts.prose_margin PROSE_JSON
"""
import json
import sys
from pathlib import Path

from fjord.backend import NINE
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Own, new_state
from scripts.compare_prose import PROMPTS


def main(path):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    data = json.loads(Path(path).read_text())
    base, new = data["engines"]
    watch = Watch(host)
    watch.start()
    model = Own(NINE, False, watch)
    if load_guard(host, memory())["halt_reason"]:
        sys.exit("memory")
    mx, net = model.mx, model.model
    result = []
    for row in data["rows"]:
        k = row["diverge_at"]
        if k is None:
            continue
        a, b = row[base]["output_ids"][k], row[new]["output_ids"][k]
        prompt = list(model.encode([dict(role="user", content=PROMPTS[row["kind"]])]))
        shared = row[base]["output_ids"][:k]
        scores = {}
        for width in (1, 2, 3):
            state = new_state(net)
            out = net(mx.array([prompt]), cache=state)[0, -1]
            for i in range(0, k, width):
                watch.check()
                out = net(mx.array([shared[i:i+width]]), cache=state)[0, -1]
                mx.eval(out, [c.state for c in state])
            out = out.astype(mx.float32)
            top = mx.sort(out)[-3:].tolist()[::-1]
            scores[width] = dict(base=out[a].item(), new=out[b].item(), top3=top)
        result.append(dict(kind=row["kind"], at=k, tokens=[a, b], text=[model.decode([a]), model.decode([b])], scores=scores))
        print(row["kind"], k, result[-1]["text"], {w: (s["base"], s["new"], s["top3"][2]) for w, s in scores.items()}, flush=True)
    Path(str(path).replace(".json", "-margin.json")).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(memory(), watch.reason)


if __name__ == "__main__":
    main(*sys.argv[1:])
