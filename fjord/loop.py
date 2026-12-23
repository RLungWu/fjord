"""Fjord's own greedy generation loop. The network itself still comes from MLX-LM.

Shapes: prompt IDs [T] become a batch of one, [1, T]. The model returns logits [1, T, V]
and only the last position [1, V] picks the next token.

Own computes every prompt from scratch. Cached keeps one snapshot of the layer state
inside a task and resumes from it on the next turn. Spec also guesses upcoming tokens and
checks them in the same pass.
"""
import time
from .backend import MLX, answer_text

PREFILL = 2048  # Same chunk as MLX-LM. Chunking changes float rounding, so keep it fixed.


def new_state(model):
    """Per-layer state: 24 linear layers hold fixed-size arrays, 8 attention layers hold growing KV."""
    if hasattr(model, "make_cache"):
        return model.make_cache()
    from mlx_lm.models.cache import make_prompt_cache
    return make_prompt_cache(model)


def snapshot(state):
    """Record layer state without copying it.

    Attention layers append KV in place, so their length is enough to rewind. Linear layers
    replace their arrays on every call and cannot rewind, so keep references to the old ones.
    """
    from mlx_lm.models.cache import ArraysCache, KVCache
    saved = []
    for layer in state:
        if type(layer) is KVCache:
            saved.append(layer.offset)
        elif type(layer) is ArraysCache:
            saved.append(list(layer.cache))
        else:
            raise TypeError("unsupported layer state: "+type(layer).__name__)
    return saved


def restore(state, saved):
    for layer, value in zip(state, saved, strict=True):
        if isinstance(value, int):
            layer.trim(layer.offset-value)
        else:
            layer.cache = list(value)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def prefill(mx, model, prompt, timing, check, state=None, done=0, mark=None, save=None):
    """Return (state, tail). The caller runs the tail, whose last position picks the first token.

    state already covers prompt[:done]. With mark, save() runs once state covers exactly
    prompt[:mark], and the rest of the prompt goes through in one step. Without mark the
    split matches MLX-LM. timing receives prefill_s, the time before the tail.
    """
    if state is None:
        state, done = new_state(model), 0
    split = len(prompt)-1 if mark is None else mark
    if not done <= split < len(prompt):
        raise ValueError("invalid prompt split")
    start = time.monotonic()
    # Prefill needs only the layer state. MLX is lazy, so the unused logits never run.
    body = prompt[done:split]
    for i in range(0, len(body), PREFILL):
        check()
        model(mx.array(body[i:i+PREFILL])[None], cache=state)
        mx.eval([c.state for c in state])
        mx.clear_cache()
    timing["prefill_s"] = time.monotonic() - start
    if save:
        save(state)
    return state, mx.array(prompt[split:])[None]


def generate(mx, model, prompt, stop_ids, budget, timing, check=lambda: None, **reuse):
    """Yield (token_id, finish_reason). The stop token is yielded and counted."""
    if not prompt or budget < 1:
        raise ValueError("empty prompt or budget")
    state, tail = prefill(mx, model, prompt, timing, check, **reuse)

    def step(tokens):  # [1, n] -> greedy ID, shape [1]
        return mx.argmax(model(tokens, cache=state)[:, -1, :], axis=-1)

    token = step(tail)
    mx.async_eval(token)
    for n in range(1, budget+1):
        # Queue the next step before reading this one, so the GPU does not wait for Python.
        # This wastes one step when a stop token arrives.
        following = None
        if n < budget:
            following = step(token[:, None])
            mx.async_eval(following)
        value = token.item()
        check()
        if value in stop_ids:
            yield value, "stop"
            return
        yield value, "length" if n == budget else None
        token = following


class Lookup:
    """Guess the next tokens by copying what followed the latest earlier match.

    Maps each 1 to 3 token sequence to the position after its most recent occurrence that
    already has a continuation. Appending and looking up take constant time.
    """
    def __init__(self, tokens, longest=3):
        self.longest, self.tokens, self.after = longest, [], {}
        for token in tokens:
            self.append(token)

    def append(self, token):
        at = len(self.tokens)
        for n in range(1, min(self.longest, at)+1):
            self.after[tuple(self.tokens[at-n:])] = at
        self.tokens.append(token)

    def guess(self, count):
        for n in range(min(self.longest, len(self.tokens)), 0, -1):
            at = self.after.get(tuple(self.tokens[-n:]))
            if at is not None:
                return self.tokens[at:at+count]
        return []


WIDTH = 3  # On the M5, one pass over 1 to 3 tokens costs the same. 4 and up cost more.


def speculate(mx, model, prompt, stop_ids, budget, timing, check=lambda: None, **reuse):
    """Same contract as generate. Every yielded token is the model's own greedy choice.

    pending holds chosen tokens the state does not cover yet, usually one. A pass runs
    pending + guess and gives the greedy choice after each position. Linear layers cannot
    rewind to the middle of a pass, so one wrong guess rewinds the whole pass and its valid
    tokens stay pending. At WIDTH no guess is added, so that pass always commits.
    """
    if not prompt or budget < 1:
        raise ValueError("empty prompt or budget")
    state, tail = prefill(mx, model, prompt, timing, check, **reuse)
    chosen = mx.argmax(model(tail, cache=state)[:, -1, :], axis=-1).item()
    # Commit the prompt's state. The snapshots below refer to these arrays.
    mx.eval([c.state for c in state])
    seen = Lookup(prompt)
    timing.update(passes=0, guessed=0, accepted=0)
    count, pending, fresh, committed = 0, [], [chosen], True
    while True:
        for token in fresh:
            count += 1
            stop = "stop" if token in stop_ids else "length" if count == budget else None
            yield token, stop
            if stop:
                return
            seen.append(token)
        check()
        # After a commit the state covers all but the newest token. After a rewind it covers none of them.
        pending = fresh[-1:] if committed else pending+fresh
        guess = seen.guess(min(WIDTH-len(pending), budget-count-1)) if len(pending) < WIDTH else []
        saved = snapshot(state) if guess else None
        logits = model(mx.array([pending+guess]), cache=state)  # [1, pending+guess, V]
        after = mx.argmax(logits[0, len(pending)-1:], axis=-1)  # [1+guess]
        mx.eval(after, [c.state for c in state])
        after = after.tolist()
        good = common_prefix(guess, after)
        timing["passes"] += 1
        timing["guessed"] += len(guess)
        timing["accepted"] += good
        fresh = after[:good+1]
        committed = good == len(guess)
        if not committed:
            restore(state, saved)


class Own(MLX):
    loop = staticmethod(generate)

    def __init__(self, path, four_bit=False, watch=None):
        super().__init__(path, four_bit, watch)
        self.stop_ids = frozenset(self.tokenizer.eos_token_ids)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def resume(self, messages, prompt, metrics):
        """Extra arguments for prefill."""
        return {}

    def reply(self, messages, budget, metrics):
        mx = self.mx
        start = time.monotonic()
        prompt = list(self.encode(messages))
        metrics.update(input_tokens=len(prompt), encode_s=time.monotonic()-start, prefill_s=None,
                       first_s=None, visible_s=None, decode_tps=None, output_ids=[])
        ids = metrics["output_ids"]
        extra = self.resume(messages, prompt, metrics)
        # Process-local wired memory hint, as MLX-LM does. It does not touch the system limit.
        # The CPU device reports no such size, then the limit stays 0, its default.
        old = mx.set_wired_limit(mx.device_info().get("max_recommended_working_set_size", 0))
        try:
            for token, stop in self.loop(mx, self.model, prompt, self.stop_ids, budget, metrics,
                                        self.watch.check if self.watch else lambda: None, **extra):
                elapsed = time.monotonic() - start
                ids.append(token)
                n = len(ids)
                if n == 1:
                    metrics["first_s"] = elapsed
                else:
                    metrics["decode_tps"] = (n-1)/(elapsed-metrics["first_s"])
                metrics.update(output_tokens=n, stop=stop)
                if metrics["visible_s"] is None and stop != "stop":
                    if answer_text(self.decode(ids), self.thinking).strip():
                        metrics["visible_s"] = elapsed
        finally:
            mx.synchronize()
            mx.set_wired_limit(old)
        text = self.decode(ids[:-1] if stop == "stop" else ids)
        if self.thinking:
            metrics["reasoning_tokens"] = len(ids) if "</think>" not in text else next(
                i for i in range(1, len(ids)+1) if "</think>" in self.decode(ids[:i])) - 1
        if stop == "length":
            raise ValueError("token_limit")
        if self.thinking and "</think>" not in text:
            raise ValueError("missing_think_end")
        return answer_text(text, self.thinking)


class Cached(Own):
    """Reuse layer state across the turns of one task.

    The chat template ends a prompt with an empty think block and drops that block once the
    answer becomes history. State after the prompt is therefore useless next turn, so the
    snapshot is taken earlier, where the rendered history ends. The previous answer is
    recomputed from the re-rendered text. Token IDs are compared before any reuse, so a
    template that rewrites history costs time but never correctness.
    """
    saved = None

    def reset(self):
        self.saved = None

    def resume(self, messages, prompt, metrics):
        history = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                                     enable_thinking=self.thinking)
        mark = min(common_prefix(prompt, history), len(prompt)-1)
        # Drop the old snapshot first. An interrupted turn must not leave a half-updated state behind.
        old, self.saved = self.saved, None
        state, done = None, 0
        if old and len(old[0]) <= mark and prompt[:len(old[0])] == old[0]:
            state, done = old[1], len(old[0])
            restore(state, old[2])
        metrics["reused_tokens"] = done

        def save(current):
            self.saved = (prompt[:mark], current, snapshot(current))
        return dict(state=state, done=done, mark=mark, save=save)


class Spec(Cached):
    loop = staticmethod(speculate)
