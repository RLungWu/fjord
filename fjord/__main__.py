import argparse
import json
import resource
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from .agent import Mock, RULES, CALC_RULES, ID_RULES, run
from .backend import MLX, DEFAULT, MODELS
from .grading import CASES, grade
from .host import doctor, memory, load_guard, Watch
from .resume import ARMS, build_jobs, check_config, load_rows, prompt_tokens

B = RULES + "先在心中逐列計算百分比，再按百分比由高到低排序，同分按 ID 升序，最後只回傳第一名的原始數值。"


def report(rows, path):
    lines = ["|設定|成功|中位秒|工具總次數|失敗|", "|---|---|---|---|---|"]
    for v in sorted({r['variant'] for r in rows}):
        group = [r for r in rows if r['variant']==v and not r['warmup']]
        if not group:
            continue
        errors = Counter(r["failure"] for r in group if r["failure"])
        median = statistics.median(r["seconds"] for r in group)
        count = sum(len(r["events"]) for r in group)
        lines.append(f"|{group[0]['status']} {v}|{len(group)-errors.total()}/{len(group)}|{median:.3f}|{count}|{dict(errors)}|")
    path.write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["doctor","bench","run"])
    parser.add_argument("--model",type=Path,nargs="?",const=DEFAULT)
    parser.add_argument("--variant",choices=["A","B","AB"],default="A")
    parser.add_argument("--case",choices=CASES,default="demo")
    parser.add_argument("--four-bit",action="store_true")
    parser.add_argument("--context",type=int,choices=[512,2048,4096,8192,16384])
    parser.add_argument("--thinking", choices=["off","on","compare"], default="off")
    parser.add_argument("--suite",choices=["core","full"],default="core")
    parser.add_argument("--calculator",choices=["off","on","ids","compare","compare-ids"],default="off")
    parser.add_argument("--engine",choices=["mlx-lm","own","cached","spec","flash"],default="mlx-lm",help="generation loop for live models")
    parser.add_argument("--resume",type=Path,nargs="+",metavar="SESSION",
                        help="earlier session folders in order, finished jobs are verified and skipped")
    args = parser.parse_args()
    if args.resume and (args.command!="bench" or args.calculator not in ARMS):
        parser.error("--resume requires bench --calculator compare or compare-ids")
    if args.calculator!="off" and (args.context or args.thinking!="off" or args.variant!="A"
                                     or (args.calculator in ARMS and args.command!="bench")):
        parser.error("calculator comparison requires baseline A and thinking off")
    if args.thinking != "off" and (not args.model or args.variant != "A" or args.context
                                   or args.command == "doctor"
                                   or (args.thinking == "compare" and args.command != "bench")):
        parser.error("thinking requires live A tool tasks, compare requires bench")
    if args.context and (args.command!="bench" or not args.model):
        parser.error("--context requires bench --model")
    if args.engine!="mlx-lm" and not args.model:
        parser.error("--engine requires --model")
    if args.engine=="flash" and (str(args.model)!="9b" or args.context):
        parser.error("--engine flash requires --model 9b and no --context")
    if args.four_bit and not args.model:
        parser.error("--four-bit requires --model")
    if str(args.model) in MODELS:
        if args.four_bit:
            parser.error(f"{args.model} is already quantized")
        args.model = MODELS[str(args.model)]
    host = doctor()
    if args.command=="doctor":
        print(json.dumps(host,indent=2))
        return
    live = bool(args.model)
    bench = args.command=="bench"
    variants = {"off": args.variant, "on": ["on"], "compare": ["off", "on"]}[args.thinking]
    if args.calculator != "off":
        variants = {**ARMS,"on":["calc"],"ids":["calcid"]}[args.calculator]
    jobs = build_jobs(variants,args.suite) if bench else [(v,args.case,False) for v in variants]
    meta = dict(host=host,suite=args.suite,calculator=args.calculator, status="measured" if live else "simulated", load_s=None,
                model=str(args.model.resolve()) if live else "mock", greedy=True, thinking=args.thinking)
    if live:
        meta.update(cache_limit_mib=64, runtime_quantization=args.four_bit, engine=args.engine)
    prompts = {}
    if args.resume:
        try:
            check_config(args.resume,meta)
            done, warmups = load_rows(args.resume,jobs)
            prompts = prompt_tokens(done+warmups)
        except (OSError, ValueError, KeyError) as exc:
            sys.exit(f"cannot resume: {exc}")
        warm = [j for j in jobs if j[2]]
        jobs = jobs[len(warm)+len(done):]
        if not jobs:
            sys.exit("cannot resume: nothing left")
        meta["resume"] = dict(sessions=[p.name for p in args.resume], skipped=len(done), remaining=len(jobs))
        print("resume: skipped",len(done),"remaining",len(jobs),"next",*jobs[0][:2],flush=True)
        jobs = warm+jobs
    out = Path("results")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out,flush=True)
    if live:
        if host["pressure"] != "normal" or host["swap_mib"] is None:
            meta.update(status="unavailable", halt_reason="preload memory check")
            (out/"config.json").write_text(json.dumps(meta,indent=2))
            sys.exit("preload memory check")
        watch = Watch(host)
        watch.start()
        (out/"config.json").write_text(json.dumps(meta,indent=2))
        from .loop import Own, Cached, Spec
        if args.engine=="flash":
            from .flash import Flash as engine
        else:
            engine = {"mlx-lm":MLX,"own":Own,"cached":Cached,"spec":Spec}[args.engine]
        model = engine(args.model, args.four_bit, watch)
        after = memory()
        if after["pressure"] == "warning":
            import time
            meta["initial_warning"] = after
            time.sleep(2)
            after = memory()
        meta.update(load_guard(host, after))
        if meta.get("initial_warning") and after["pressure"] == "warning":
            meta["halt_reason"] = "sustained warning"
        if watch.reason:
            meta["halt_reason"] = watch.reason
        meta.update(load_s=model.load_s, template=model.tokenizer.chat_template,
                    quantization=model.quantization)
        if args.resume and not meta.get("halt_reason"):
            try:
                check_config(args.resume,meta,after_load=True)
            except ValueError as exc:
                meta["halt_reason"] = f"cannot resume: {exc}"
    else:
        model = Mock()
    (out/"config.json").write_text(json.dumps(meta,indent=2))
    if meta.get("halt_reason"):
        sys.exit(meta["halt_reason"])
    if args.context:
        from .probe import probe
        return probe(model,args.context,out)
    rows = []
    for v,case,warm in jobs:
        before = memory() if live else {}
        if live and watch.reason:
            (out/"halt.txt").write_text(watch.reason)
            sys.exit(watch.reason)
        if before.get("pressure")=="critical":
            sys.exit("critical")
        if live:
            model.thinking = v == "on"
            model.mx.reset_peak_memory()
        rules = {"B":B,"calc":CALC_RULES,"calcid":ID_RULES}.get(v,RULES)
        trace = run(model,CASES[case],rules,calculator={"calc":True,"calcid":"ids"}.get(v,False),
                    emit=lambda e: None if bench else print(json.dumps(e),flush=True))
        after = memory() if live else {}
        swap = None
        if before.get("swap_mib") is not None and after.get("swap_mib") is not None:
            swap = after["swap_mib"]-before["swap_mib"]
        trace.update(thinking=v=="on",case=case,variant=v,warmup=warm,status=meta["status"],failure=grade(case,trace),
                     before=before,after=after,swap_delta_mib=swap,
                     rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if live else None,
                     mlx_peak_bytes=model.mx.get_peak_memory() if live else None)
        if live:
            trace.update(watch_stop=watch.reason, peak_swap_delta_mib=watch.peak_delta_mib)
        rows.append(trace)
        with (out/"runs.jsonl").open("a") as f:
            print(json.dumps(trace),file=f)
        print(v,case,"warmup" if warm else "",trace["failure"] or "PASS",round(trace["seconds"],3),flush=True)
        if not bench:
            for turn in trace["turns"]:
                print({k:v for k,v in turn.items() if k!="raw"})
        report(rows,out/"report.md")
        if args.resume and trace["turns"][0]["input_tokens"] != prompts[v]:
            sys.exit("cannot resume: prompt length differs")
        if ((live and watch.reason) or after.get("pressure")=="critical" or (swap or 0)>512
                or before.get("pressure")==after.get("pressure")=="warning"):
            sys.exit("memory stop")
    print((out/"report.md").read_text())
    return int(any(r["failure"] for r in rows if not r["warmup"]))


if __name__ == "__main__":
    sys.exit(main())
