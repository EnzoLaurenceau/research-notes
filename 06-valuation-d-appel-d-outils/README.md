# 06 · Reproducing BFCL tool-calling scores on a local quantized model, and what the serving layer does to them

## Problem

The Berkeley Function Calling Leaderboard (BFCL) publishes per-category accuracies for full-precision models served by their authors. People who run a 4B model locally, quantized to 4 bits behind llama.cpp, want to know how far they are from those numbers. Two things get in the way. The local run is usually small, so its noise can hide or invent a gap. And the local server is often wrapped in a proxy that adds its own system prompt, which the benchmark never sees but the model does.

This piece runs the five single-turn BFCL categories on Qwen3.5-4B (Q4_K_M, llama.cpp) twice: once through a local proxy with its default system prompt left on, once with that prompt turned off. Both runs are scored with the official BFCL AST checker.

## Method

`bfcl_local.py` (standard library only, plus the `bfcl-eval` checker imported at runtime):

- Categories: `simple_python`, `multiple`, `parallel`, `parallel_multiple`, `irrelevance` from BFCL v4 data. 20 questions per category, drawn with `random.Random(0)` so both arms see the same 100 questions.
- Each question goes to an OpenAI-compatible `/v1/chat/completions` endpoint with native `tools`, temperature 0, seed 0, thinking disabled (`chat_template_kwargs.enable_thinking = false`), 400 output tokens at most.
- BFCL parameter types (`dict`, `float`, `tuple`, `any`) are rewritten to JSON Schema. Dotted function names such as `math.factorial` are not valid OpenAI tool names, so they are sent as `math_factorial` and mapped back before scoring.
- Scoring: `ast_checker` from `bfcl-eval` (Apache-2.0, ShishirPatil/gorilla), not copied here. `irrelevance` passes when the model makes no call. A reply with no tool call on a category that expects one counts as `no_call`.
- Each category gets a 95 % Wilson interval. The reference is the published non-live score of Qwen3-4B-Instruct-2507 (FC), read from a copy of the leaderboard taken on 2026-11-27. Qwen3.5-4B has no row in that copy, so this is the nearest published model, not the same one.
- `test_bfcl_local.py` checks the type rewrite, the name round trip, the irrelevance rule, known Wilson values, the reproducibility of the sample and the "reference outside the interval" flag.

## Results

Measured 2026-12-20 on an Intel i5-12600K with an AMD Radeon RX 6600 XT (8 GB, Vulkan), Windows 11, llama.cpp build 11149 (commit d2e54583c), Qwen3.5-4B Q4_K_M GGUF, Python 3.13.2.

| category | proxy prompt on | proxy prompt off | 95 % Wilson (off) | Qwen3-4B-2507 FC, published |
|---|---|---|---|---|
| simple_python | 15/20 | 16/20 | 58.4-91.9 | 95.5 |
| multiple | 18/20 | 19/20 | 76.4-99.1 | 93.5 |
| parallel | 7/20 | 12/20 | 38.7-78.1 | 92.5 |
| parallel_multiple | 7/20 | 17/20 | 64.0-94.8 | 90.0 |
| irrelevance | 16/20 | 19/20 | 76.4-99.1 | 88.75 |
| total | 63/100 | 83/100 | | |

- The proxy prompt costs 20 points out of 100 on the same questions. It adds a median of 717 prompt tokens per question (1 131 against 414) and it is written in another language. With it on, the model often answers the question in that language instead of calling the tool: `no_call` goes from 4 to 16. Median time per question goes from 8.9 s to 14.8 s.
- With the prompt off, three categories are compatible with the published reference (the reference falls inside the interval). Two are not: `simple_python` (16/20, upper bound 91.9 against 95.5) and `parallel` (12/20, upper bound 78.1 against 92.5). The `parallel` gap is the only one that is large: the model writes one call where two or more are asked, or describes the calls in prose.
- 20 questions per category give intervals about 25 to 40 points wide. At this size, only a gap of roughly 15 points or more can be told apart from noise. The 1.5-point differences that separate neighbours on the leaderboard cannot.
- 2 of the 17 failures in the clean arm are `JSONDecodeError`: the server returned tool arguments that were not valid JSON. They are counted as failures, not retried.

## Reproduce

Needs Python 3, a local OpenAI-compatible server with tool support (this run used llama.cpp `llama-server` behind the proxy), and the BFCL checker: `pip download bfcl-eval`, unpack it, and point `BFCL_EVAL_DIR` at the folder that contains the `bfcl_eval` package (its `data/` folder holds the questions).

```
python -m pytest -q
BFCL_EVAL_DIR=/path/to/unpacked python bfcl_local.py run --model <name> --per-cat 20 --url http://127.0.0.1:8080/v1/chat/completions --out runs/clean.jsonl
python bfcl_local.py report runs/clean.jsonl
```

`--body-extra '<json>'` adds fields to every request, which is how the proxy's prompt was turned off for the second arm. The two runs from 2026-12-20 are in `runs/` (one JSON line per question, with the calls and the first 200 characters of any text reply in the clean run). Placeholder e-mail addresses that some BFCL questions contain are replaced by `<email>` in the saved files; scoring happened before that.

## Limits

- 20 questions per category. The intervals are wide and the per-category conclusions above are only as strong as they are.
- The reference is a different model (Qwen3-4B-Instruct-2507), and the published runs use full precision. The gap mixes model version, 4-bit quantization and llama.cpp's chat template and tool-call parser; this run does not separate them.
- Thinking was off. With thinking on, the score could differ: not measured.
- Only the five single-turn categories. BFCL v4 also scores multi-turn, web search and memory, where small models fall further behind: not measured.
- One proxy and one system prompt. The 20-point drop says that a hidden system prompt can move this benchmark a lot, not how much any other proxy would move it.

Written with AI coding agents; experiments run and checked by Enzo Laurenceau.
