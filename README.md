# Fjord

[繁體中文](README.zh-TW.md) · [Benchmark details](docs/benchmarks.md) · [MIT](LICENSE)

Fjord is an experimental inference runtime for multi-turn LLM tasks on Apple Silicon. It reuses model state between tool calls and predicts short, repeated spans from the prompt. MLX-LM runs the network. Fjord controls the generation loop.

On a **24 GB M5 MacBook Air**, prompt lookup reduced median task time from **5.00 to 3.98 seconds** across 32 CSV tasks. Both engines produced identical token sequences on all 32 tasks and solved 24. Free-form writing showed little benefit.

**Latest:** a [DFlash](https://github.com/z-lab/dflash) draft model cut total time on 32 tool tasks from **109 to 57 seconds** against the cached engine, with identical tokens (MLX 0.33.0, one run per task, no calculator tool). See the [write-up in Traditional Chinese](docs/dflash.zh-TW.md).

![Median task times and per-case savings in two independent comparisons](docs/latency.svg)

## Try it without a model

From the repository root with Python 3.11+ and a POSIX shell, run

```sh
bin/fjord run
python3 -m unittest
```

The simulated agent lists the fixture directory, reads `runs.csv`, and selects the completed run with the highest success rate. Look for `r03` (45/50) and `simulated A` with 1/1 passed. This checks the tool and grading pipeline. MLX tests skip when MLX is absent.

## Run on Apple Silicon

Use a Mac with Metal access, working memory monitoring and [uv](https://docs.astral.sh/uv/). The setup uses Python 3.14, MLX 0.33.0 and MLX-LM 0.31.3. Published benchmarks were measured on MLX 0.32.2 unless stated otherwise. Check local snapshots first.

```sh
bin/fjord doctor
uv venv .venv314 --python 3.14
uv pip install --python .venv314/bin/python -r requirements.txt
```

If the pinned snapshot is missing, the following optional download fetches about 6 GB from [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit). Use the default Hugging Face cache under your home directory.

```sh
.venv314/bin/hf download mlx-community/Qwen3.5-9B-4bit --revision 8b2b98c00a6b4d291155e4890773ca8f769aee53
```

Verify the files offline, then run one task or the five-case benchmark (three repetitions each).

```sh
.venv314/bin/python scripts/check_9b.py
.venv314/bin/python -m unittest
bin/fjord run --model 9b --engine spec --case ratio
bin/fjord bench --model 9b --engine spec
```

A graded failure can return exit code 1 even when the benchmark completes. Inspect the summary and local traces in `results/`. Keep traces private. They can include prompts, file contents and local paths.

## How a turn works

```mermaid
flowchart TD
    A[Task and conversation] --> B[Render prompt tokens]
    B --> C{Matching snapshot?}
    C -->|Yes| D[Restore state and prefill suffix]
    C -->|No| E[Prefill full prompt]
    D --> F[Greedy decode or verify prompt guesses]
    E --> F
    F --> G{Agent output}
    G -->|Tool request| H[Validate and execute tool]
    H --> I[Record event and append observation]
    I --> B
    G -->|Final answer| J[Grade against fixture]
```

| Engine | What changes |
|---|---|
| `mlx-lm` | Default MLX-LM generation path |
| `own` | Fjord greedy loop with full prefill each turn |
| `cached` | Saves attention and recurrent state before the template rewrites the prompt tail. Reuses it only after checking the token prefix. |
| `spec` | Adds up to two guesses from prior text and verifies them together. Restores the snapshot on a miss. |
| `flash` | Adds a DFlash draft model that guesses up to 15 tokens per pass. 9B only. Needs a [separate 2.6 GB download](docs/dflash.zh-TW.md#自己試). |

State resets between tasks. The executor restricts file access to small text files in the case directory and records tool outcomes. Optional arithmetic runs in a built-in calculator. Model output never runs as shell commands.

## Scope of v0.1

The [paired experiments](docs/benchmarks.md) compare Fjord engines on one machine and one quantized model. One cache comparison changed a source filename. The writing probes also diverged. No comparison against `mlx_lm.server` has been run. That is the next baseline.

See [generation code](fjord/loop.py), [agent loop](fjord/agent.py), and [tool boundaries](fjord/tools.py). The MIT license covers Fjord code. Model weights are distributed separately.
