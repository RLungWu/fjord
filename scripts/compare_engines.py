"""Replay recorded prompts through MLX-LM and Fjord's loop on one set of weights.

Usage: python -m scripts.compare_engines SESSION VARIANT
Each distinct prompt of round one runs once per engine, order alternating.
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

from fjord.agent import CALC_RULES, ID_RULES, QUERY, RULES
from fjord.backend import MLX, NINE
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Own


def prompts(path, variant):
    """Rebuild each turn's messages exactly as agent.run built them."""
    seen = set()
    cases = set()
    for row in map(json.loads, (Path(path)/"runs.jsonl").open()):
        if row["warmup"] or row["variant"] != variant or row["case"] in cases:
            continue
        cases.add(row["case"])
        messages = [dict(role="system", content=dict(A=RULES, calc=CALC_RULES, calcid=ID_RULES)[variant]),
                    dict(role="user", content=QUERY)]
        budget = 1024
        for i, turn in enumerate(row["turns"]):
            key = json.dumps(messages, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                yield dict(name=f"{row['case']}#{i}", messages=list(messages), budget=budget,
                           raw=turn["raw"], input_tokens=turn["input_tokens"], output_tokens=turn["output_tokens"])
            budget -= turn["output_tokens"]
            if i < len(row["events"]):
                messages += [dict(role="assistant", content=turn["raw"]),
                             dict(role="user", content=json.dumps(row["events"][i], ensure_ascii=False))]


def spy(model):
    """Collect token IDs from the unmodified MLX-LM path."""
    inner = model.stream

    def stream(*args, **kwargs):
        model.ids = []
        for part in inner(*args, **kwargs):
            # The final response repeats no token: it carries the stop token or the last one.
            model.ids.append(part.token)
            yield part
    model.stream = stream


def call(engine, model, item):
    model.mx.reset_peak_memory()
    metrics = {}
    reply = MLX.reply if engine == "mlx-lm" else Own.reply
    try:
        text = reply(model, item["messages"], item["budget"], metrics)
        error = None
    except ValueError as exc:
        text, error = None, str(exc)
    ids = metrics.pop("output_ids", None) or model.ids
    return dict(metrics, ids=ids, text=text, error=error, peak=model.mx.get_peak_memory())


def extras(items):
    """Budget cutoffs, and one prompt long enough to need two prefill chunks."""
    for n in (1, 2, 5):
        yield dict(items[0], name=f"budget-{n}", budget=n, raw=None)
    messages = [dict(role="user", content="通關密語是 K73。"+" padding"*2200+"\n請問通關密語是什麼？只回答密語本身，不要解說。")]
    yield dict(name="two-chunks", messages=messages, budget=32, raw=None)


def main(session, variant):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    out = Path("results")/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-engines")
    out.mkdir(parents=True)
    print(out, flush=True)
    watch = Watch(host)
    watch.start()
    model = Own(NINE, False, watch)
    spy(model)
    guard = load_guard(host, memory())
    (out/"config.json").write_text(json.dumps(dict(host=host, status="measured", session=str(session), variant=variant,
                                                   load_s=model.load_s, **guard), indent=2))
    if guard["halt_reason"]:
        sys.exit(guard["halt_reason"])
    items = list(prompts(session, variant))
    for engine in ("mlx-lm", "own"):
        call(engine, model, items[0])
    rows = []
    for i, item in enumerate(items+list(extras(items))):
        order = ("mlx-lm", "own") if i % 2 == 0 else ("own", "mlx-lm")
        got = {engine: call(engine, model, item) for engine in order}
        a, b = got["mlx-lm"], got["own"]
        row = dict(name=item["name"], same_ids=a["ids"] == b["ids"],
                   same_result=(a["text"], a["error"], a["stop"]) == (b["text"], b["error"], b["stop"]),
                   same_record=None if item["raw"] is None else
                   (b["text"], b["input_tokens"], b["output_tokens"]) == (item["raw"], item["input_tokens"], item["output_tokens"]),
                   first=order[0], **got)
        rows.append(row)
        with (out/"pairs.jsonl").open("a") as f:
            print(json.dumps(row, ensure_ascii=False), file=f)
        print(row["name"], a["input_tokens"], a["output_tokens"], row["same_ids"], row["same_result"], row["same_record"], flush=True)
    bad = [r["name"] for r in rows if not r["same_ids"] or not r["same_result"] or r["same_record"] is False]
    print("pairs", len(rows), "mismatched", bad)
    for engine in ("mlx-lm", "own"):
        print(engine, "first_s", round(median(r[engine]["first_s"] for r in rows), 4), "decode_tps",
              round(median(r[engine]["decode_tps"] for r in rows if r[engine]["decode_tps"]), 2),
              "peak", max(r[engine]["peak"] for r in rows))
    print("memory", memory(), watch.reason, watch.peak_delta_mib)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
