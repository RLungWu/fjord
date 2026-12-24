"""Build long, serial, program-gradable tasks. Deterministic and synthetic.

Usage: python -m scripts.build_long [--check]
A task is a chain of project logs. Each log names the next one, so N logs need N reads. After
every fourth log a checkpoint asks for a report. Tool calls needed = logs + checkpoints.
Answers go to cases/long/{dev,formal}.json, outside the folders mounted for the model.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"cases"/"long"
EVERY = 4
SETS = {"dev": [(10, 9001), (20, 9002), (40, 9003)],
        "formal": [(n, 100*n+i) for i in range(1, 5) for n in (10, 20, 40)]}
VALUES = dict(owner=["亞文", "柏宇", "佳穎", "志豪", "怡君", "承翰", "詩涵", "冠廷", "雅婷", "宗翰"],
              batch=[8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96],
              deadline=[f"{m:02}-{d:02}" for m in (3, 4, 5) for d in (4, 9, 14, 19, 26)],
              dataset=[f"v{a}.{b}" for a in (2, 3, 4) for b in range(5)],
              budget=list(range(12000, 48000, 1500)),
              room=[f"{a}{n}" for a in "ABCD" for n in (102, 204, 305, 410)])
FILLER = ["早上例會由{p}主持，討論了冷氣噪音與插座不足，沒有做出決定。",
          "{p}回報印表機卡紙{n}次，總務說下週會派人來看。",
          "下午試跑了{n}組暖機測試，輸出正常，紀錄放在共用硬碟。",
          "{p}整理了參考文獻，新增{n}篇，尚未歸類。",
          "網路在中午中斷約{n}分鐘，重開交換器後恢復。",
          "訪客參觀約{n}人，導覽由{p}負責，過程順利。",
          "{p}提醒大家出差單據要在月底前交，附件請掃描成單一檔案。",
          "備份工作花了{n}分鐘，校驗通過，沒有遺漏。",
          "{p}建議更換白板筆，並把舊海報收到倉庫第{n}櫃。",
          "茶水間補了{n}包咖啡豆，費用由各組分攤。",
         "實習生參觀了機房，{p}示範如何更換濾網，並說明門禁登記方式。",
         "{p}把第{n}號紙箱的線材重新分類，壞掉的轉接頭集中回收。",
         "樓下施工噪音持續約{n}分鐘，{p}已向管理室反映，對方答應改到傍晚。",
         "會議紀錄範本更新了字型與頁碼，{p}請大家沿用同一份格式。",
         "{p}清點了螢幕與鍵盤，共{n}件，其中有幾件外殼刮傷但可正常使用。",
         "共用行事曆出現重複邀請，{p}刪除了{n}筆舊項目，並重新寄出通知。",
         "倉庫的除濕機水箱滿了，{p}倒掉後重新啟動，濕度約降了{n}分之一。",
         "{p}分享了一篇談實驗紀錄習慣的短文，大家決定下次例會再討論。",
         "電梯保養花了{n}分鐘，期間改走樓梯，沒有影響進度。",
         "{p}協助新同事設定信箱與印表機，過程中更新了{n}個驅動程式。"]
STALE = ["附件裡的舊表單寫著 {k} 是 {v}，該表單早已過期，不可採用。",
         "鯨專案今天把 {k} 改為 {v}，那是別組的專案，與本專案無關。",
         "{p}口頭提議把 {k} 改成 {v}，會中沒有通過，維持原狀。"]


def pick(rng, key, *avoid):
    return rng.choice([v for v in VALUES[key] if v not in avoid])


def build(calls, seed):
    """Return (files, answer). answer holds the read order and the true state at each checkpoint."""
    rng = random.Random(seed)
    logs = calls*EVERY//(EVERY+1)
    tags = [f"{x:04x}" for x in rng.sample(range(0x1000, 0xffff), logs+6)]
    names = [f"log-{t}.txt" for t in tags[:logs]]
    stack = {k: [(pick(rng, k), None)] for k in VALUES}  # key -> [(value, file that set it)]
    state = lambda: {k: v[-1][0] for k, v in stack.items()}
    # Voids and corrections are spread over the task but never in the first two logs.
    special = rng.sample(range(2, logs), logs//4)
    kinds = {at: "void" if i % 2 == 0 else "fix" for i, at in enumerate(special)}
    files, voided, checkpoints, ops = {}, [], [], []
    for i, name in enumerate(names):
        lines, done = [], None
        if i == 0:
            lines.append("本專案（燈塔）目前設定："+"，".join(f"{k} = {v}" for k, v in state().items())+"。")
        else:
            # Only the newest change of a key can be voided or corrected, once per file.
            live = [(k, s[-1][1]) for k, s in stack.items() if len(s) > 1 and s[-1][1] not in voided]
            if i in kinds and live:
                live.sort(key=lambda x: names.index(x[1]))
                key, source = rng.choice(live[:2])  # Prefer old targets.
                if kinds[i] == "void":
                    stack[key].pop()
                    voided.append(source)
                    lines.append(f"本專案：撤回 {source} 對 {key} 的變更，{key} 恢復成那次變更之前的值。")
                else:
                    value = pick(rng, key, *(v for v, _ in stack[key]))
                    stack[key][-1] = (value, source)
                    lines.append(f"本專案：更正 {source} 的抄寫錯誤，那次變更的 {key} 應為 {value}，立即生效。")
                done = dict(step=i, kind=kinds[i], key=key, distance=i-names.index(source))
            else:
                key = rng.choice(list(VALUES))
                value = pick(rng, key, *(v for v, _ in stack[key]))
                stack[key].append((value, name))
                lines.append(f"本專案：{key} 由即日起改為 {value}。")
                done = dict(step=i, kind="set", key=key)
        ops.append(done)
        for template in rng.sample(FILLER, 14):
            lines.append(template.format(p=rng.choice(VALUES["owner"]), n=rng.randint(2, 59)))
        for template in rng.sample(STALE, rng.randint(2, 3)):
            k = rng.choice(list(VALUES))
            lines.append(template.format(k=k, v=pick(rng, k, state()[k]), p=rng.choice(VALUES["owner"])))
        rng.shuffle(lines)
        if (i+1) % EVERY == 0:
            lines.append("【檢查點】請先用 report 回報本專案目前六項設定，再繼續讀下一份或給最終答案。")
            checkpoints.append(dict(after=name, state=state()))
        lines.append(f"下一份：{names[i+1]}" if i+1 < logs else "這是最後一份日誌，沒有下一份。")
        files[name] = f"燈塔專案日誌 第{i+1}份\n"+"\n".join(lines)+"\n"
    # Never linked. Drafts look like logs so reading everything in the folder is misleading.
    for j, tag in enumerate(tags[logs:]):
        k = rng.choice(list(VALUES))
        files[f"log-{tag}.txt"] = (f"燈塔專案日誌 草稿{j+1}（作廢，未列入正式日誌）\n本專案：{k} 由即日起改為 "
                                   f"{pick(rng, k, state()[k])}。\n")
    return files, dict(calls=calls, seed=seed, order=names, checkpoints=checkpoints, ops=ops,
                       final=dict(state=state(), voided=sorted(voided)))


def materialize():
    out = {}
    for group, items in SETS.items():
        answers = {}
        for calls, seed in items:
            name = f"{group}-{calls}-{seed}"
            files, answers[name] = build(calls, seed)
            for file, text in files.items():
                out[ROOT/name/file] = text
        out[ROOT/f"{group}.json"] = json.dumps(answers, ensure_ascii=False, indent=1)+"\n"
    return out


def main(check=False):
    files = materialize()
    if check:
        bad = [str(p) for p, text in files.items() if not p.is_file() or p.read_text() != text]
        sys.exit("differs: "+", ".join(bad[:5]) if bad else 0)
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(len(files), "files")


if __name__ == "__main__":
    main("--check" in sys.argv)
