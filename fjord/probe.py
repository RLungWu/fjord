"""Manual single-length probe. Keep the lookup request at the end."""
import json
import resource
import time
from .host import memory


def probe(model, length, out):
    before = memory()
    if before["pressure"] != "normal" or before["swap_mib"] is None:
        raise SystemExit("context probe needs normal pressure and available swap telemetry")
    def prompt(n):
        return [dict(role="user", content="通關密語是 K73。以下是無關資料。"+" padding"*n+"\n請問通關密語是什麼？只回答密語本身，不要解說。")]
    n = length-len(model.encode(prompt(0)))
    for _ in range(3):
        n += length-len(model.encode(prompt(n)))
    messages = prompt(n)
    if len(model.encode(messages)) != length:
        raise SystemExit("tokenizer cannot produce requested length")
    model.mx.reset_peak_memory()
    data = dict(prompt=messages[0]["content"],status="measured",before=before,target=length)
    start = time.monotonic()
    try:
        data["answer"] = model.reply(messages,128,data)
        data["passed"] = data["answer"].strip()=="K73" and data["stop"]=="stop"
    except Exception as exc:
        data.update(passed=False,error=str(exc))
    data.update(seconds=time.monotonic()-start,after=memory(),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mlx_peak_bytes=model.mx.get_peak_memory())
    swap = data["after"]["swap_mib"]
    data["swap_delta_mib"] = None if swap is None else swap-before["swap_mib"]
    data["halt"] = (swap is None or data["swap_delta_mib"]>512
                    or data["after"]["pressure"]!="normal" or not data["passed"])
    (out/"probe.json").write_text(json.dumps(data,indent=2))
    print(data)
    return int(data["halt"])
