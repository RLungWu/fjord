"""Is a cached/uncached divergence rounding or a bug? Score both candidate tokens under several prompt splits.

Usage: python -m scripts.split_margin CACHE_RESULT_DIR CASE
No state is reused except in the row named "replayed snapshots".
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from fjord.agent import ID_RULES, QUERY
from fjord.backend import NINE
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Own, new_state, restore, snapshot


def main(folder, case):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    row = next(r for r in map(json.loads, (Path(folder)/"pairs.jsonl").open()) if r["case"] == case)
    config = json.loads((Path(folder)/"config.json").read_text())
    if config["variant"] != "calcid":
        sys.exit("expects a calcid result")
    turns = list(zip(row["own"]["turns"], row["cached"]["turns"]))
    at, a, b = next((i, x["output_ids"], y["output_ids"]) for i, (x, y) in enumerate(turns) if x["output_ids"] != y["output_ids"])
    k = next(j for j, (p, q) in enumerate(zip(a, b)) if p != q)
    watch = Watch(host)
    watch.start()
    model = Own(NINE, False, watch)
    guard = load_guard(host, memory())
    if guard["halt_reason"]:
        sys.exit(guard["halt_reason"])
    mx, net = model.mx, model.model
    messages = [dict(role="system", content=ID_RULES), dict(role="user", content=QUERY)]
    prompts = []
    for i in range(at+1):
        prompts.append(list(model.encode(messages)))
        if i < at:
            messages += [dict(role="assistant", content=row["own"]["turns"][i]["raw"]),
                         dict(role="user", content=json.dumps(row["own"]["events"][i], ensure_ascii=False))]
    marks = [t["reused_tokens"] for t in row["cached"]["turns"][1:at+1]]
    prompt, total = prompts[at], len(prompts[at])
    assert total == turns[at][0]["input_tokens"]

    def feed(ids, state):
        watch.check()
        out = net(mx.array([ids]), cache=state)[:, -1, :]
        mx.eval(out, [c.state for c in state])
        return out

    def score(state, rest):
        """Finish the prompt, replay the shared answer tokens, compare the two candidates."""
        out = feed(rest, state)
        for token in a[:k]:
            out = feed([token], state)
        out = out[0].astype(mx.float32)
        x, y = out[a[k]].item(), out[b[k]].item()
        return dict(own_choice=x, cached_choice=y, margin=x-y, top=mx.argmax(out).item(), dtype=str(net(mx.array([[1]])).dtype))

    results = {}
    for name, cuts in {"own split": [total-1], "single pass": [], "cached turn split, fresh": [marks[-1], total-7],
                       "all snapshot cuts, fresh": marks+[total-7], "half": [total//2], "quarters": [total//4, total//2, 3*total//4],
                       "last 7": [total-7], "last 32": [total-32], "one third": [total//3]}.items():
        state, last = new_state(net), 0
        for cut in cuts:
            feed(prompt[last:cut], state)
            last = cut
        results[name] = score(state, prompt[last:])
    # Same path as Cached: every turn, including discarded answers, with rewinds.
    state, done, saved = new_state(net), 0, None
    for i, ids in enumerate(prompts):
        if saved:
            restore(state, saved)
        mark = (marks+[total-7])[i]
        feed(ids[done:mark], state)
        saved, done = snapshot(state), mark
        if i < at:
            feed(ids[mark:], state)
            for token in row["cached"]["turns"][i]["output_ids"]:
                feed([token], state)
    results["replayed snapshots"] = score(state, prompt[done:])
    for name, r in results.items():
        print(f"{name:28} own={r['own_choice']:.4f} cached={r['cached_choice']:.4f} margin={r['margin']:+.4f} top={r['top']} {r['dtype']}")
    out = Path("results")/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-margin.json")
    out.write_text(json.dumps(dict(source=str(folder), case=case, turn=at, position=k, tokens=[a[k], b[k]], results=results), indent=2))
    print(out, memory(), watch.reason)


if __name__ == "__main__":
    main(*sys.argv[1:])
