# Fjord v0.1 experiments

[English overview](../README.md) · [繁體中文](../README.zh-TW.md) · [Lab notes](../PROGRESS.md)

## Tool calls · measured on 2026-12-23

M5 MacBook Air, 24 GB, Qwen3.5-9B 4-bit. Each session loaded the weights once, warmed both engines on the demo, then alternated engine order by case. Each engine ran each of the 32 cases once with Chinese prompts and the ID-aware calculator. Each task had 1,024 generated tokens and a 180-second timeout. Medians include failed answers. The small, related CSV tasks favor repeated filenames, tool syntax and JSON.

| Session | Median seconds per task | Passed | Identical output IDs across all turns |
|---|---|---|---|
| A · own → cached | 7.350 → 5.828 | 23 → 24 | 31/32 |
| B · cached → spec | 5.002 → 3.983 | 24 → 24 | 32/32 |

All 32 tasks ran faster in each pair. The two cached baselines were recorded at different times. Do not multiply the speedups. In A, the source chosen for extra21 changed from north-21 to east-21. Recomputing with different prefill splits also changed the choice. The exact numerical cause remains unresolved.

In B, the model accepted 1,001 of 2,178 guessed tokens. In separate writing probes, speedups ranged from 0.97× to 1.17×. All four outputs diverged. Writing quality was not graded.

## Context sweep · measured

![Cold and follow-up time to first token across seven prompt lengths](context.svg)

The cached engine answered two different retrieval questions about a synthetic log. At 128K, the first token took 439.24 seconds on the initial request and 1.334 seconds on the follow-up. MLX peak allocation reached 11.18 GB. This tests state reuse on a shared prefix. The questions differ, so the ratio cannot isolate the cache effect.

Lengths increased in order, with three trials per length through 16K and one each above. Sustained load and length are confounded. 128K was the last length tested. Long-document reasoning and maximum capacity remain unmeasured.

## Repeat locally

Complete the [Mac setup](../README.md#run-on-apple-silicon). Plug in, close competing workloads and allow idle time between sessions. Run each command separately from the repository root.

```sh
.venv314/bin/python -m scripts.compare_cache calcid own cached
.venv314/bin/python -m scripts.compare_cache calcid cached spec
.venv314/bin/python -m scripts.compare_prose cached spec
.venv314/bin/python -m scripts.context_limit
```

The [paired runner](../scripts/compare_cache.py) writes config.json and pairs.jsonl under a new local results directory. Exit code 1 after the summary indicates a token mismatch. Check the differing cases and grades separately. Memory checks can also halt a run. Keep incomplete runs separate. Raw logs stay local.

The latency chart uses median seconds and 100 × (1 − candidate seconds / baseline seconds) per case. The context chart uses the rounded values from the lab notes. No simulated throughput estimates enter either chart.
