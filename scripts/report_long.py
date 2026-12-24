"""Summarize long-task runs. Grades are recomputed from the recorded events. Tasks stopped by memory
protection count as failures and are listed.

Usage: python -m scripts.report_long RESULT_DIR [RESULT_DIR ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from fjord.long import grade

LONG = Path(__file__).resolve().parents[1]/"cases"/"long"


def fed(turn):
    return turn["input_tokens"]-turn.get("reused_tokens", 0)


def again(row):
    """Tokens re-fed because history was rewritten: the turn after a compaction minus a usual turn."""
    turns = [t for t in row["turns"] if t["kind"] == "act" and t["input_tokens"]]
    jumps = [row["turns"][c["turn"]] for c in row["compactions"] if c["turn"] < len(row["turns"])]
    jumps = [t for t in jumps if t["input_tokens"]]
    usual = median(fed(t) for t in turns[1:] if t not in jumps) if len(turns) > len(jumps)+1 else 0
    return sum(max(0, round(fed(t)-usual)) for t in jumps)


def speed(rows, part):
    """Median decode tokens/s over the first or last five turns of each task."""
    got = [t["decode_tps"] for r in rows for t in part([t for t in r["turns"] if t["kind"] == "act" and t.get("decode_tps")])]
    return median(got) if got else float("nan")


def main(*folders):
    answers = {k: v for g in ("dev", "formal") for k, v in json.loads((LONG/f"{g}.json").read_text()).items()}
    rows, stopped = [], []
    for f in map(Path, folders):
        rows += map(json.loads, (f/"runs.jsonl").open()) if (f/"runs.jsonl").is_file() else []
        stopped += map(json.loads, (f/"halted.jsonl").open()) if (f/"halted.jsonl").is_file() else []
    keys = [(r["model"], r["policy"], r["task"]) for r in rows]
    if len(keys) != len(set(keys)):
        sys.exit("duplicate tasks")
    for r in rows:
        assert grade(answers[r["task"]], r) == r["grade"], r["task"]
    print("|模型|記憶|步數|完成|全程無誤|最終狀態對|檢查點|首次出錯步數|格式或無效|重複|多餘回報|秒/完成題|總秒|首→尾 tokens/s|輸入計算 tokens|改寫歷史重算|筆記 tokens/秒|最長輸入|MLX 峰值 GB|單題 swap 增量 MiB|")
    print("|"+"---|"*20)
    for model, policy in dict.fromkeys((r["model"], r["policy"]) for r in rows):
        mine = [r for r in rows if (r["model"], r["policy"]) == (model, policy)]
        for calls in (*sorted({r["grade"]["needed"] for r in mine}), "全部"):
            some = [r for r in mine if calls in ("全部", r["grade"]["needed"])]
            g = [r["grade"] for r in some]
            passed, seconds = sum(x["complete"] for x in g), sum(r["seconds"] for r in some)
            turns = [t for r in some for t in r["turns"] if t["input_tokens"]]
            notes = [t for t in turns if t["kind"] == "note"]
            print("|"+"|".join(map(str, [
                model, policy, calls, f"{passed}/{len(some)}", f"{sum(x['clean'] for x in g)}/{len(some)}", f"{sum(x['state_ok'] for x in g)}/{len(some)}",
                f"{sum(x['right_reports'] for x in g)}/{sum(x['checkpoints'] for x in g)}",
                "、".join(str(x["first_error"] or "無") for x in g), sum(x["invalid"] for x in g), sum(x["repeats"] for x in g), sum(x["extra_reports"] for x in g),
                f"{seconds/passed:.1f}" if passed else "null", f"{seconds:.0f}",
                f"{speed(some, lambda t: t[:5]):.1f}→{speed(some, lambda t: t[-5:]):.1f}",
                sum(map(fed, turns)), sum(map(again, some)), f"{sum(t['output_tokens'] or 0 for t in notes)}/{sum(t.get('seconds', 0) for t in notes):.0f}", max(t["input_tokens"] for t in turns),
                f"{max(r['mlx_peak_bytes'] for r in some)/1e9:.2f}", max(r["swap_delta_mib"] for r in some)]))+"|")
        print(f"\n{model} {policy} 首因", dict(Counter(r["grade"]["causes"][0]["cause"] for r in mine if r["grade"]["causes"])),
              "中止", dict(Counter(r["error"] for r in mine if r["error"])),
              "整輪 swap 峰值增量", max(r["session_peak_swap_mib"] for r in mine), "\n")
    slept = [(r["task"], r["slept_s"]) for r in rows if r.get("slept_s", 0) > 5]
    if slept:
        print("期間電腦曾睡眠，計時不可靠:", slept)
    for r in stopped:
        print("記憶體保護中止（算失敗，未列入上表）:", r["model"], r["policy"], r["task"], r["error"])


if __name__ == "__main__":
    main(*sys.argv[1:])
