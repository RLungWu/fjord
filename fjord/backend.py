import os
import time
from pathlib import Path

CACHE = Path.home()/".cache/huggingface/hub"
DEFAULT = CACHE/"models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"


def answer_text(text, thinking):
    if not thinking:
        return text
    _, marker, answer = text.partition("</think>")
    return answer.lstrip() if marker else ""


class MLX:
    thinking = False

    def __init__(self, path, four_bit=False, watch=None):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        self.watch = watch
        self.mx = mx
        self.stream = stream_generate
        start = time.monotonic()
        self.model, self.tokenizer, config = load(
            str(path.resolve(strict=True)), tokenizer_config={"trust_remote_code": False},
            lazy=four_bit, return_config=True)
        if four_bit:
            from mlx_lm.utils import quantize_model
            if config.get("quantization"):
                raise ValueError("requires unquantized source")
            # Evaluate one parameter at a time to release source weights early.
            mx.set_cache_limit(64 * 1024**2)
            self.model, config = quantize_model(self.model, config, 64, 4)
            from mlx.utils import tree_flatten
            for _, param in tree_flatten(self.model.parameters()):
                mx.eval(param)
            mx.clear_cache()
        mx.set_cache_limit(64 * 1024**2)
        self.quantization = config.get("quantization")
        mx.synchronize()
        self.load_s = time.monotonic() - start

    def encode(self, messages):
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   enable_thinking=self.thinking)

    def reply(self, messages, budget, metrics):
        start = time.monotonic()
        ids = self.encode(messages)
        # Single sequence [T] of token IDs, no padded batch.
        metrics.update(input_tokens=len(ids), first_s=None, visible_s=None, decode_tps=None)
        text = ""
        for part in self.stream(self.model, self.tokenizer, prompt=ids, max_tokens=budget):
            if self.watch:
                self.watch.check()
            elapsed = time.monotonic() - start
            if metrics["first_s"] is None:
                metrics["first_s"] = elapsed
            text += part.text
            if self.thinking and "</think>" not in text:
                metrics["reasoning_tokens"] = part.generation_tokens
            if metrics["visible_s"] is None and answer_text(text, self.thinking).strip():
                metrics["visible_s"] = elapsed
            n = part.generation_tokens
            metrics.update(output_tokens=n, stop=part.finish_reason)
            if n > 1 and elapsed > metrics["first_s"]:
                metrics["decode_tps"] = (n-1)/(elapsed-metrics["first_s"])
        if metrics["stop"] == "length":
            raise ValueError("token_limit")
        if self.thinking and "</think>" not in text:
            raise ValueError("missing_think_end")
        return answer_text(text, self.thinking)


NINE = CACHE/"models--mlx-community--Qwen3.5-9B-4bit/snapshots/8b2b98c00a6b4d291155e4890773ca8f769aee53"
