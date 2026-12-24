"""Cost of one 4-bit matmul pass against the number of rows, synthetic weights, no model.

Usage: PYTHON -m scripts.width_kernels [LABEL]
Shapes follow the 9B MLP: [1, T, 4096] -> 12288 twice, then 12288 -> 4096, bfloat16, group 64.
Eight distinct blocks (about 0.68 GB) are chained so weights come from memory, not cache.
MLX_METAL_GPU_ARCH=applegpu_g16g selects the kernels of the previous GPU generation.
Prints one JSON line. ms is the median over shuffled rounds, scaled to the 32 layers.
"""
import json
import os
import random
import sys
import time
from statistics import median

import mlx.core as mx

WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16, 17, 20, 24, 32, 48, 64)
BLOCKS, LAYERS, ROUNDS = 8, 32, 15


def weight(rows, cols):  # Quantized [rows, cols], maps cols -> rows.
    q = mx.quantize(mx.random.normal((rows, cols)).astype(mx.bfloat16)*0.01, group_size=64, bits=4)
    mx.eval(q)
    return q


def main(label="default"):
    mx.random.seed(0)
    blocks = [(weight(12288, 4096), weight(12288, 4096), weight(4096, 12288)) for _ in range(BLOCKS)]
    mul = lambda x, w: mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=4)
    inputs = {T: mx.random.normal((1, T, 4096)).astype(mx.bfloat16) for T in WIDTHS}
    mx.eval(inputs)

    def run(T):
        x = inputs[T]
        for gate, up, down in blocks:
            x = x+mul(mul(x, gate)*mul(x, up), down)*0.01
        mx.synchronize()
        start = time.perf_counter()
        mx.eval(x)
        return (time.perf_counter()-start)*1000*LAYERS/BLOCKS

    times = {T: [] for T in WIDTHS}
    order, rng = list(WIDTHS), random.Random(0)
    for i in range(ROUNDS+2):
        rng.shuffle(order)
        for T in order:
            ms = run(T)
            if i > 1:
                times[T].append(ms)
    print(json.dumps(dict(label=label, mlx=mx.__version__, arch=os.environ.get("MLX_METAL_GPU_ARCH"),
                          ms={T: round(median(v), 2) for T, v in times.items()},
                          low={T: round(min(v), 2) for T, v in times.items()})))


if __name__ == "__main__":
    main(*sys.argv[1:])
