"""DFlash with near-choice acceptance: speed against correctness, one model load.

Usage: PYTHON -m scripts.compare_slack          measure (strict, 0.5, 1, 2) and save outputs
       PYTHON -m scripts.compare_slack grade RESULT.json   grade saved outputs, no model
Speed and grading are separate, so generated code can be read before it is run in a sandbox.
"""
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEVELS = [None, 0.5, 1.0, 2.0]
ROWS = [("Nora", "Taipei", 3, 1250), ("Ivan", "Osaka", 12, 989), ("Mei", "Hanoi", 7, 1431), ("Omar", "Cairo", 5, 676),
        ("Lena", "Oslo", 9, 1808), ("Raj", "Pune", 16, 545)]
TABLE = "name,city,count,price\n"+"\n".join(",".join(map(str, r)) for r in ROWS)
OBJECTS = [dict(zip(("name", "city", "count", "price"), r)) for r in ROWS]
END = " Show each step briefly. End with one line: Answer: <number>"
PROSE = dict(
    explain="請用三段話解釋為什麼天空是藍色的。",
    tides="請用淺白的中文說明潮汐是怎麼形成的，以及為什麼一天通常有兩次漲潮。",
    letter="請寫一封短信給鄰居，為昨晚聚會太吵道歉，語氣誠懇但不要太正式。",
    story="Write a short story about a lighthouse keeper who finds a message in a bottle.",
    advice="Explain to a beginner how to keep a sourdough starter alive, in a friendly tone.",
    rewrite="請把下面這段話改寫得更口語，保留所有重點與數字：\n這款筆電重 1.24 公斤，充飽電約 18 分鐘可達 50%，"
            "連續播放影片可用 15 小時。它沒有風扇，因此長時間運算時會降速約 30%，休息後才會恢復。")
MATH = dict(
    trip=("A shop sells pens at 14 each and notebooks at 37 each. Ann buys 9 pens and 6 notebooks and pays with 500. "
          "How much change does she get?", 500-9*14-6*37),
    tank=("A tank holds 940 liters. It loses 17 liters per hour for 13 hours, then gains 26 liters per hour for 8 hours. "
          "How many liters does it hold?", 940-17*13+26*8),
    count=("How many integers from 1 to 400 are divisible by 7 but not by 3?", sum(n % 7 == 0 and n % 3 != 0 for n in range(1, 401))),
    sums=("What is 478 * 63 - 2915?", 478*63-2915),
    pay=("Tom earns 23 per hour for the first 40 hours and 34 per hour after that. He works 53 hours, then pays 187 in tax. "
         "How much is left?", 23*40+34*13-187))
JSONS = dict(
    convert=("把以下 CSV 轉成 JSON 陣列，每列一個物件，數字用數字型別，只輸出 JSON。\n"+TABLE, OBJECTS),
    total=("把以下 CSV 轉成 JSON 陣列，每列一個物件，加上 total 欄位等於 count 乘以 price，數字用數字型別，只輸出 JSON。\n"+TABLE,
           [dict(o, total=o["count"]*o["price"]) for o in OBJECTS]),
    sort=("把以下 CSV 依 price 由大到小排序後轉成 JSON 陣列，每列一個物件，數字用數字型別，只輸出 JSON。\n"+TABLE,
          sorted(OBJECTS, key=lambda o: -o["price"])))
CODE = dict(
    merge=("Write a Python function merge(intervals) that merges overlapping or touching closed intervals given as a list of "
           "[start, end] lists and returns a sorted list of lists. Output only one Python code block.",
           "assert merge([[5,8],[1,3],[2,4],[8,9]])==[[1,4],[5,9]]; assert merge([])==[]; assert merge([[1,10],[2,3]])==[[1,10]]"),
    roman=("Write a Python function roman(n) that converts an integer from 1 to 3999 to a Roman numeral string. "
           "Output only one Python code block.",
           "assert [roman(n) for n in (4,9,14,40,944,1994,3999)]==['IV','IX','XIV','XL','CMXLIV','MCMXCIV','MMMCMXCIX']"))
CASES = [("prose", k, v) for k, v in PROSE.items()]+[("math", k, v[0]+END) for k, v in MATH.items()]
CASES += [("json", k, v[0]) for k, v in JSONS.items()]+[("code", k, v[0]) for k, v in CODE.items()]


def fenced(text):
    found = re.search(r"```\w*\n(.*?)```", text, re.S)
    return found.group(1) if found else text


def correct(group, name, text):
    if group == "math":
        found = re.findall(r"Answer:\D*?(-?[\d,]+(?:\.\d+)?)", text)
        return bool(found) and float(found[-1].replace(",", "")) == MATH[name][1]
    if group == "json":
        try:
            return json.loads(fenced(text)) == JSONS[name][1]
        except ValueError:
            return False
    rules = '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal "/dev/null"))'
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder)/"case.py"
        file.write_text(fenced(text)+"\n"+CODE[name][1]+"\n")
        try:
            return subprocess.run(["sandbox-exec", "-p", rules, sys.executable, "-I", str(file)], cwd=folder,
                                  capture_output=True, timeout=10).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def summary(rows, graded):
    for group in ("prose", "math", "json", "code"):
        for level in LEVELS:
            part = [r for r in rows if r["group"] == group and r["slack"] == level]
            spent = sum((r["output_tokens"]-1)/r["decode_tps"] for r in part)
            tokens, accepts = sum(r["output_tokens"] for r in part), [a for r in part for a in r["accepts"]]
            print(f"{group:6} slack {str(level):5} tok/s {(tokens-len(part))/spent:6.1f} accepted/round {sum(accepts)/len(accepts):5.2f} "
                  f"loose tokens {sum(len(r['loose']) for r in part):3}/{tokens} mean logprob {sum(r['logprob']*r['output_tokens'] for r in part)/tokens:.3f}",
                  f"correct {sum(r['correct'] for r in part)}/{len(part)} wrong {[r['name'] for r in part if not r['correct']]}" if graded and group != "prose" else "")


def measure():
    from fjord.backend import NINE
    from fjord.flash import Flash
    from fjord.host import Watch, doctor, load_guard, memory
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    watch = Watch(host)
    watch.start()
    # Load in steps like the 35B: with other apps open, one eager 5 GB read kept pressure at warning.
    import mlx_lm
    load = mlx_lm.load
    mlx_lm.load = lambda *args, **more: load(*args, **{**more, "lazy": True})
    engine = Flash(NINE, False, watch)
    mlx_lm.load = load
    engine.load_slowly(128*1024**2, 0.5)  # About 20 s, so the system can reclaim file cache as it goes.
    guard = load_guard(host, memory())
    if guard["halt_reason"] or watch.reason:
        sys.exit("load stop: "+str(guard["halt_reason"] or watch.reason))
    mx, text = engine.mx, getattr(engine.model, "language_model", engine.model)

    def call(prompt, budget, slack):
        metrics, engine.slack = {}, slack
        messages = [dict(role="user", content=prompt)]
        try:
            engine.reply(messages, budget, metrics)
        except ValueError as exc:
            if str(exc) != "token_limit":
                raise
        return messages, metrics
    call("你好", 24, 1.0)
    rows, start = [], time.monotonic()
    out = ROOT/"results"/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-slack.json")
    partial = out.with_suffix(".jsonl").open("w")
    for i, (group, name, prompt) in enumerate(CASES):
        for level in LEVELS[i % 4:]+LEVELS[:i % 4]:  # Rotate, so heat does not favor one level.
            messages, got = call(prompt, 220 if group == "prose" else 420, level)
            head, ids = list(engine.encode(messages)), got["output_ids"]
            # How likely the plain 9B finds this text, in one pass without any draft.
            # Logits in slices of 32 rows: all rows at once would need over 1 GB.
            hidden, score = text.model(mx.array([head+ids[:-1]]))[0, len(head)-1:], 0.0
            mx.eval(hidden)
            for j in range(0, len(ids), 32):
                logits = text.lm_head(hidden[j:j+32]).astype(mx.float32)
                picked = mx.take_along_axis(logits, mx.array(ids[j:j+32])[:, None], axis=-1)[:, 0]
                score += (picked-mx.logsumexp(logits, axis=-1)).sum().item()
            rows.append(dict(group=group, name=name, slack=level, text=engine.decode(ids).replace("<|im_end|>", ""),
                             logprob=score/len(ids), peak=mx.get_peak_memory(),
                             pressure=memory()["pressure"], **got))
            partial.write(json.dumps(rows[-1], ensure_ascii=False)+"\n")
            partial.flush()
            mx.reset_peak_memory()
            del hidden, logits, picked
            mx.clear_cache()
            watch.check()
    out.write_text(json.dumps(dict(host=host, status="measured", mlx=__import__("importlib.metadata", fromlist=["version"]).version("mlx"),
                                   levels=LEVELS, rows=rows, after=memory(), watch_stop=watch.reason,
                                   peak_swap_delta_mib=watch.peak_delta_mib), ensure_ascii=False, indent=1))
    summary(rows, False)
    print(out, round(time.monotonic()-start), "s", memory(), watch.reason, "peak GB", round(max(r["peak"] for r in rows)/1e9, 2), "stops", sorted({r["stop"] for r in rows}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["grade"]:
        rows = json.loads(Path(sys.argv[2]).read_text())["rows"]
        for r in rows:
            r["correct"] = None if r["group"] == "prose" else correct(r["group"], r["name"], r["text"])
        summary(rows, True)
    else:
        measure()
