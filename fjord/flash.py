"""Block drafting with a DFlash model, checked by the target in one pass. Text only, greedy.

The method and the state replay follow github.com/z-lab/dflash (MIT, commit 1a3834c), rewritten
here for the installed MLX-LM without patching its classes.

One round, block of B positions:
  draft   [newest token, mask * (B-1)] -> B-1 guesses in one pass. It reads the target's hidden
          states of all earlier tokens (context) through extra keys and values.
  verify  target runs [newest token, guesses] and gives its own greedy choice after each one.
  commit  keep the inputs that turned out right. Attention layers drop the rest by length. Linear
          layers cannot rewind, so their recurrence is replayed over the kept inputs from recorded
          projections. That reads no weights.
Invariant between rounds: target state and draft context cover every token except the newest.
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.gated_delta import gated_delta_update
from mlx_lm.models.qwen3 import MLP
from mlx.utils import tree_flatten

from .backend import CACHE, NINE
from .loop import PREFILL, Cached, common_prefix, new_state

# Block draft model for NINE, bfloat16.
NINE_FLASH = CACHE/"models--z-lab--Qwen3.5-9B-DFlash/snapshots/5fc3b3d474760f18c516db87d84c37edbfd3ede6"
SMALL = Path(__file__).resolve().parents[1]/"models"

TOP = 3


class Attention(nn.Module):
    def __init__(self, c, sliding):
        super().__init__()
        dim, self.heads, self.kv_heads, size = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.window = c["sliding_window"] if sliding else None
        self.scale, self.size = size**-0.5, size
        self.q_proj = nn.Linear(dim, self.heads*size, bias=False)
        self.k_proj = nn.Linear(dim, self.kv_heads*size, bias=False)
        self.v_proj = nn.Linear(dim, self.kv_heads*size, bias=False)
        self.o_proj = nn.Linear(self.heads*size, dim, bias=False)
        self.q_norm = nn.RMSNorm(size, eps=c["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(size, eps=c["rms_norm_eps"])
        self.theta = c["rope_parameters"]["rope_theta"]

    def rope(self, x, offset):
        return mx.fast.rope(x, self.size, traditional=False, base=self.theta, scale=1.0, offset=offset)

    def pair(self, x, offset):  # [1, T, D] -> keys and values [1, kv_heads, T, size]
        split = lambda y: y.reshape(1, x.shape[1], self.kv_heads, self.size)
        keys = self.k_norm(split(self.k_proj(x))).transpose(0, 2, 1, 3)
        return self.rope(keys, offset), split(self.v_proj(x)).transpose(0, 2, 1, 3)

    def __call__(self, x, context):
        n, B = context.offset, x.shape[1]
        q = self.q_norm(self.q_proj(x).reshape(1, B, self.heads, self.size)).transpose(0, 2, 1, 3)
        keys, values = self.pair(x, n)
        if n:
            keys = mx.concatenate([context.keys[..., :n, :], keys], axis=2)
            values = mx.concatenate([context.values[..., :n, :], values], axis=2)
        mask = None
        if self.window:  # Sliding layers are causal inside the block, the full layer sees all of it.
            row, col = mx.arange(n, n+B)[:, None], mx.arange(n+B)[None]
            mask = (col <= row) & ((col >= n) | (row-col < self.window))
        out = mx.fast.scaled_dot_product_attention(self.rope(q, n), keys, values, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(1, B, -1))


class Layer(nn.Module):
    def __init__(self, c, sliding):
        super().__init__()
        self.self_attn = Attention(c, sliding)
        self.mlp = MLP(c["hidden_size"], c["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])

    def __call__(self, x, context):
        h = x+self.self_attn(self.input_layernorm(x), context)
        return h+self.mlp(self.post_attention_layernorm(h))


class Draft(nn.Module):
    """Embedding and lm_head belong to the target and are passed in."""
    def __init__(self, c):
        super().__init__()
        extra = c["dflash_config"]
        self.block, self.mask_id, self.taps = extra["block_size"], extra["mask_token_id"], tuple(extra["target_layer_ids"])
        self.fc = nn.Linear(len(self.taps)*c["hidden_size"], c["hidden_size"], bias=False)
        self.hidden_norm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.layers = [Layer(c, kind == "sliding_attention") for kind in c["layer_types"]]
        self.norm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])

    def new_context(self):
        return [KVCache() for _ in self.layers]

    def absorb(self, hidden, context):
        """Add target hidden states [1, T, taps*D] of newly committed tokens."""
        x = self.hidden_norm(self.fc(hidden))
        for layer, c in zip(self.layers, context):
            c.update_and_fetch(*layer.self_attn.pair(x, c.offset))

    def propose(self, newest, count, context, text):
        """count guesses for the tokens after newest, shape [1, count]."""
        x = text.model.embed_tokens(mx.array([[newest]+[self.mask_id]*count]))
        for layer, c in zip(self.layers, context):
            x = layer(x, c)
        return mx.argmax(text.lm_head(self.norm(x[:, 1:])), axis=-1)


def load_draft(path, bits=4):
    """The quantized copy is kept in models/, which git ignores, so later loads stay small."""
    config = json.loads((path/"config.json").read_text())
    if config["architectures"] != ["DFlashDraftModel"]:
        raise ValueError("unsupported draft")
    draft = Draft(config)
    draft.eval()
    small = SMALL/f"{path.parent.parent.name}-{path.name[:8]}-{bits}bit.safetensors"
    if bits and small.is_file():
        nn.quantize(draft, 64, bits)
        draft.load_weights(str(small))
    else:
        draft.load_weights(str(path/"model.safetensors"))
        if bits:
            nn.quantize(draft, 64, bits)
    # One array at a time, so the bfloat16 source is released as it is converted.
    for _, value in tree_flatten(draft.parameters()):
        mx.eval(value)
        mx.clear_cache()
    if bits and not small.is_file():
        small.parent.mkdir(exist_ok=True)
        mx.save_safetensors(str(small), dict(tree_flatten(draft.parameters())))
    return draft


def linear_attention(m, x, cache, record):
    """MLX-LM's GatedDeltaNet for one unpadded sequence. record receives what a replay needs."""
    B, S, _ = x.shape
    qkv = m.in_proj_qkv(x)
    z = m.in_proj_z(x).reshape(B, S, m.num_v_heads, m.head_v_dim)
    b, a = m.in_proj_b(x), m.in_proj_a(x)
    keep = m.conv_kernel_size-1
    past = cache[0] if cache[0] is not None else mx.zeros((B, keep, m.conv_dim), dtype=x.dtype)
    window = mx.concatenate([past, qkv], axis=1)
    cache[0] = mx.contiguous(window[:, -keep:, :])
    q, k, v = [t.reshape(B, S, h, d) for t, h, d in zip(
        mx.split(nn.silu(m.conv1d(window)), [m.key_dim, 2*m.key_dim], -1),
        [m.num_k_heads, m.num_k_heads, m.num_v_heads], [m.head_k_dim, m.head_k_dim, m.head_v_dim])]
    scale = k.shape[-1]**-0.5
    q = (scale**2)*mx.fast.rms_norm(q, None, 1e-6)
    k = scale*mx.fast.rms_norm(k, None, 1e-6)
    if record is not None:
        record.append((m, window, q, k, v, a, b, cache[1]))
    out, cache[1] = gated_delta_update(q, k, v, a, b, m.A_log, m.dt_bias, cache[1], None)
    cache.advance(S)
    return m.out_proj(m.norm(out, z).reshape(B, S, -1))


def forward(text, tokens, state, taps, record=None):
    """tokens [1, T] -> normalized last hidden [1, T, D] and tapped layer outputs [1, T, taps*D]."""
    core = text.model
    x, tapped = core.embed_tokens(tokens), []
    mask = create_attention_mask(x, state[core.fa_idx])
    for i, (layer, c) in enumerate(zip(core.layers, state)):
        y = layer.input_layernorm(x)
        h = x+(linear_attention(layer.linear_attn, y, c, record) if layer.is_linear else layer.self_attn(y, mask, c))
        x = h+layer.mlp(layer.post_attention_layernorm(h))
        if i in taps:
            tapped.append(x)
    return core.norm(x), mx.concatenate(tapped, axis=-1)


def rewind(state, record, keep, width):
    """Undo a pass over width inputs except its first keep."""
    if keep == width:
        return
    replay = iter(record)
    for c in state:
        if isinstance(c, KVCache):
            c.trim(width-keep)
            continue
        m, window, q, k, v, a, b, old = next(replay)
        _, c[1] = gated_delta_update(*(t[:, :keep] for t in (q, k, v, a, b)), m.A_log, m.dt_bias, old, None)
        c[0] = mx.contiguous(window[:, keep:keep+m.conv_kernel_size-1, :])


def generate(model, draft, prompt, stop_ids, budget, timing, check=lambda: None, block=None, slack=None,
             state=None, done=0, mark=None, save=None):
    """Yield (token, finish_reason) like loop.generate.

    slack None: every token is the target's greedy choice. Otherwise a guess also passes when it is
    among the target's TOP choices and its logit is at most slack below the best one, so output may
    differ from plain decoding. A guess that ends the reply must always be the greedy choice.

    state, done, mark, save work as in loop.prefill. state is one flat list, the target's layers
    then the draft's context, so loop.snapshot and loop.restore handle both together.
    """
    import time
    if not prompt or budget < 1:
        raise ValueError("empty prompt or budget")
    text = getattr(model, "language_model", model)
    block = block or draft.block
    if state is None:
        state, done = new_state(model)+draft.new_context(), 0
    split = len(prompt)-1 if mark is None else mark
    if not done <= split < len(prompt):
        raise ValueError("invalid prompt split")
    both, layers = state, len(text.model.layers)
    state, context = both[:layers], both[layers:]
    start = time.monotonic()
    # The same split as loop.prefill: chunks up to split, then the rest in one step.
    for i in [*range(done, split, PREFILL), split]:
        check()
        if i == split and save:
            save(both)
        part = prompt[i:min(i+PREFILL, split)] if i < split else prompt[split:]
        last, hidden = forward(text, mx.array([part]), state, draft.taps)
        draft.absorb(hidden, context)
        mx.eval([c.state for c in state], [c.state for c in context])
        mx.clear_cache()
    chosen = mx.argmax(text.lm_head(last[:, -1:])[0], axis=-1).tolist()
    timing.update(prefill_s=time.monotonic()-start, rounds=0, guessed=0, accepted=0, accepts=[], loose=[])
    count, fresh = 0, chosen
    while True:
        for token in fresh:
            count += 1
            stop = "stop" if token in stop_ids else "length" if count == budget else None
            yield token, stop
            if stop:
                return
        check()
        newest, guesses = fresh[-1], min(block-1, budget-count-1)
        inputs = mx.array([[newest]])
        if guesses:
            guess = draft.propose(newest, guesses, context, text)
            mx.async_eval(guess)
            inputs = mx.concatenate([inputs, guess], axis=1)
        record = []
        last, hidden = forward(text, inputs, state, draft.taps, record)
        logits = text.lm_head(last)
        after = mx.argmax(logits, axis=-1)
        near = None
        if slack is not None and guesses:
            scores = logits[0, :-1].astype(mx.float32)
            mine = mx.take_along_axis(scores, inputs[0, 1:, None], axis=-1)
            near = (scores.max(axis=-1)-mine[:, 0] <= slack) & ((scores > mine).sum(axis=-1) < TOP)
            mx.async_eval(near)
        mx.async_eval(after, hidden)
        inputs, after = inputs[0].tolist(), after[0].tolist()
        if near is None:
            good = common_prefix(inputs[1:], after)
        else:
            passed = [g == a or (n and g not in stop_ids) for g, a, n in zip(inputs[1:], after, near.tolist())]
            good = (passed+[False]).index(False)
            timing["loose"] += [count+i for i in range(good) if inputs[i+1] != after[i]]  # Output positions.
        rewind(state, record, good+1, len(inputs))
        draft.absorb(hidden[:, :good+1], context)
        # Start committing now, so it overlaps with Python work.
        mx.async_eval([c.state for c in state], [c.state for c in context])
        timing["rounds"] += 1
        timing["guessed"] += guesses
        timing["accepted"] += good
        timing["accepts"].append(good)
        fresh = inputs[1:good+1]+[after[good]]


class Flash(Cached):
    """Cached with a block draft."""
    draft, block, slack = None, None, None

    def __init__(self, path, four_bit=False, watch=None):
        if path != NINE:
            raise ValueError("the draft model only fits the 9B")
        self.draft = load_draft(NINE_FLASH)  # First, so a one-time conversion never overlaps the 9B.
        super().__init__(path, four_bit, watch)

    def loop(self, mx_, model, prompt, stop_ids, budget, timing, check, **reuse):
        return generate(model, self.draft, prompt, stop_ids, budget, timing, check, self.block, self.slack, **reuse)
