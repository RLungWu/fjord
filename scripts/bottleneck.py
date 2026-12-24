"""Where does the time go, and how far is it from what the machine can do?

Usage: python -m scripts.bottleneck [all|width [MODEL]]    (width runs only part 3, default model 9b)
1. raw:    sustained read bandwidth and matmul rate, no model.
2. parts:  each component type chained over all its layers, for one token and for 2048.
3. width:  cost of one forward pass over 1..32 tokens at a 1K context.
4. python: time to build one step's graph versus running it.
Every group rests first, because the Air slows down after about 80 busy seconds.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import median

from fjord.backend import MODELS
from fjord.host import Watch, doctor, load_guard, memory
from fjord.loop import Own, new_state, restore, snapshot


def main(only="all", name="9b"):
    host = doctor()
    if host["pressure"] != "normal" or host["swap_mib"] is None:
        sys.exit("preload memory check")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    result = dict(host=host, status="measured", model=str(MODELS[name]))

    def timed(build, repeats=5):
        """Median seconds. build returns lazy arrays, the first run is discarded."""
        times = []
        for _ in range(repeats+1):
            mx.synchronize()
            start = time.perf_counter()
            mx.eval(build())
            times.append(time.perf_counter()-start)
        return median(times[1:])

    if only != "width":
        # 1. Reads only: the reduction output is tiny, 3 GB is far beyond any cache.
        big = mx.zeros((3, 256, 1024, 1024), dtype=mx.float32)+1
        mx.eval(big)
        read = big.nbytes/timed(lambda: mx.max(big))/1e9
        del big
        mx.clear_cache()
        rates = {}
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            a, b = (mx.random.normal((4096, 4096)).astype(dtype) for _ in range(2))
            mx.eval(a, b)
            rates[str(dtype).split(".")[-1]] = 2*4096**3/timed(lambda: a@b)/1e12
            del a, b
        mx.clear_cache()
        result["raw"] = dict(read_gb_s=read, matmul_tflops=rates)
        print("raw", result["raw"], flush=True)

    watch = Watch(host)
    watch.start()
    model = Own(MODELS[name], False, watch)
    guard = load_guard(host, memory())
    if guard["halt_reason"]:
        sys.exit(guard["halt_reason"])
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    text = model.model.language_model
    layers = text.model.layers
    linear = [l for l in layers if l.is_linear]
    attention = [l for l in layers if not l.is_linear]
    size = lambda modules: sum(v.nbytes for m in modules for _, v in tree_flatten(m.parameters()))
    groups = dict(mlp=([l.mlp for l in layers], lambda x, T: chain(x, layers, lambda l, y: l.mlp(y))),
                  linear_attn=([l.linear_attn for l in linear], lambda x, T: chain(x, linear, lambda l, y: l.linear_attn(y))),
                  self_attn=([l.self_attn for l in attention],
                             lambda x, T: chain(x, attention, lambda l, y: l.self_attn(y, "causal" if T > 1 else None))),
                  lm_head=([text.lm_head], lambda x, T: mx.argmax(text.lm_head(x[:, -1:]), axis=-1)))

    def chain(x, items, call):
        for l in items:
            x = x+call(l, l.input_layernorm(x))
        return x

    # 2. Residual and norm are included in every chained group.
    result["parts"] = {}
    for T in (1, 2048) if only != "width" else ():
        time.sleep(15)
        x = mx.random.normal((1, T, 4096)).astype(mx.bfloat16)*0.1
        mx.eval(x)
        rows = {}
        for name, (modules, call) in groups.items():
            # A single token is too short to time alone, so queue ten independent passes.
            n = 10 if T == 1 else 1
            seconds = timed(lambda: [call(x*(1+i/100), T) for i in range(n)])/n
            rows[name] = dict(ms=seconds*1000, bytes=size(modules), gb_s=size(modules)/seconds/1e9)
        ids = mx.random.randint(0, 1000, (1, T))
        whole = timed(lambda: mx.argmax(model.model(ids, cache=new_state(model.model))[:, -1], axis=-1))
        rows["whole_step"] = dict(ms=whole*1000)
        result["parts"][T] = rows
        watch.check()
        print("T", T, {k: {a: round(b, 3) for a, b in v.items()} for k, v in rows.items()}, flush=True)

    # 3. Rewind with snapshots so each width starts from the same 1K state.
    time.sleep(15)
    state = new_state(model.model)
    mx.eval(model.model(mx.random.randint(0, 1000, (1, 1024)), cache=state)[:, -1])
    saved = snapshot(state)
    width = {}
    for T in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 17, 24, 32):
        ids = mx.random.randint(0, 1000, (1, T))

        def step():
            restore(state, saved)
            return mx.argmax(model.model(ids, cache=state), axis=-1), [c.state for c in state if not hasattr(c, "offset")]
        width[T] = timed(step, 9)*1000
        watch.check()
    result["width_ms"] = width
    print("width", {k: round(v, 2) for k, v in width.items()}, flush=True)

    # 4. Same one-token step, split into graph building and execution.
    ids, build, total = mx.array([[5]]), [], []
    for _ in range(20):
        restore(state, saved)
        mx.synchronize()
        start = time.perf_counter()
        out = mx.argmax(model.model(ids, cache=state)[:, -1], axis=-1)
        built = time.perf_counter()
        mx.eval(out)
        build.append(built-start)
        total.append(time.perf_counter()-start)
    result["python"] = dict(build_ms=median(build)*1000, total_ms=median(total)*1000)
    result.update(model_bytes=size([text]), embed_bytes=size([text.model.embed_tokens]), after=memory(),
                  watch_stop=watch.reason, peak_swap_delta_mib=watch.peak_delta_mib)
    print("python", result["python"], "model bytes", result["model_bytes"], "embed", result["embed_bytes"], result["after"])
    out = Path("results")/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-bottleneck.json")
    out.write_text(json.dumps(result, indent=2))
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
