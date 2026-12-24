"""Offline estimate: draft tokens by copying from the prompt, verify several per forward pass.

Usage: python -m scripts.simulate_lookup CACHE_RESULT_DIR BOTTLENECK_JSON
SIMULATED. Uses recorded token IDs and measured pass costs, no model runs.
Linear layers cannot rewind to the middle of a pass. After a rejected draft the state returns
to the last snapshot and the accepted tokens join the next pass, which makes that pass wider.
"""
import json
import sys
from pathlib import Path

from fjord.agent import ID_RULES, QUERY
from fjord.backend import NINE


def lookup(context, longest, k):
    """Continue the most recent earlier occurrence of the longest matching suffix."""
    for n in range(longest, 0, -1):
        tail = context[-n:]
        for i in range(len(context)-n-1, -1, -1):
            if context[i:i+n] == tail:
                return context[i+n:i+n+k]
    return []


def cost(width, table):
    points = sorted(table)
    if width >= points[-1]:
        return table[points[-1]]*width/points[-1]
    for a, b in zip(points, points[1:]):
        if a <= width <= b:
            return table[a]+(table[b]-table[a])*(width-a)/(b-a)


def simulate(prompt, output, k, longest, table, cap=99):
    """The first output token comes from prefill in both methods."""
    done, pending, ms, passes, proposed, accepted = 1, 1, 0.0, 0, 0, 0
    while done < len(output):
        draft = lookup(prompt+output[:done], longest, min(k, cap-pending))[:len(output)-done] if pending < cap else []
        good = 0
        while good < len(draft) and draft[good] == output[done+good]:
            good += 1
        ms += cost(pending+len(draft), table)
        passes += 1
        proposed += len(draft)
        accepted += good
        gained = min(good+1, len(output)-done)
        pending = 1 if good == len(draft) else pending+good+1
        done += gained
    return ms, passes, proposed, accepted


def main(folder, profile):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(NINE), local_files_only=True)
    table = {int(k): v for k, v in json.loads(Path(profile).read_text())["width_ms"].items()}
    turns = []
    for row in map(json.loads, (Path(folder)/"pairs.jsonl").open()):
        messages = [dict(role="system", content=ID_RULES), dict(role="user", content=QUERY)]
        for i, turn in enumerate(row["own"]["turns"]):
            prompt = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                        enable_thinking=False, return_dict=False))
            assert len(prompt) == turn["input_tokens"]
            turns.append((prompt, turn["output_ids"]))
            if i < len(row["own"]["events"]):
                messages += [dict(role="assistant", content=turn["raw"]),
                             dict(role="user", content=json.dumps(row["own"]["events"][i], ensure_ascii=False))]
    tokens = sum(len(o)-1 for _, o in turns)
    base = tokens*table[1]
    print("turns", len(turns), "decoded tokens", tokens, "baseline ms", round(base))
    # cap is the widest pass allowed. At the cap no draft is added, so the pass always commits.
    for longest, k, cap in [(3, 1, 99), (3, 2, 99), (3, 3, 99), (3, 5, 99), (3, 16, 99), (3, 1, 2), (3, 1, 3), (3, 2, 3),
                            (3, 1, 4), (3, 2, 4), (3, 3, 4), (3, 5, 6), (3, 7, 8), (3, 9, 10), (3, 11, 12), (3, 15, 16), (3, 7, 16), (3, 31, 32), (2, 2, 3), (5, 2, 3)]:
            total = [sum(x) for x in zip(*(simulate(p, o, k, longest, table, cap) for p, o in turns))]
            print(f"ngram<={longest} k={k:2} cap={cap:2} decode speedup {base/total[0]:.2f}x tokens/pass {tokens/total[1]:.2f} accepted {total[3]/max(total[2],1):.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
