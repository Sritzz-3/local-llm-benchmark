# Offline LLM Benchmark: Llama 3.2 3B vs Phi-4-mini vs Mistral 7B on Apple Silicon

Running small language models **entirely offline** with Ollama, and measuring what it costs in speed, memory and quality. Three models, three quantization levels, one 16 GB laptop.

**Hardware:** MacBook Air, Apple M5, 16 GB unified memory, macOS Tahoe 26.7.1
**Software:** Ollama `<run: ollama --version and fill in>`, Python 3, `ollama` / `pydantic` / `pandas` Python packages
**Models:** `llama3.2:3b`, `phi4-mini` (3.8B), `mistral:7b` (all Ollama default Q4_K_M unless stated)

## Key findings

1. **Speed tracks model size.** At Q4_K_M, generation runs at about 58 tok/s (Llama 3B), 48 tok/s (Phi4-mini) and 28 tok/s (Mistral 7B). Run-to-run variation is under 1 tok/s.
2. **Q4 loses no measurable accuracy on my test set but is 1.5-1.6x faster than Q8** and uses about a third less memory. Mistral Q8 needs 8.2 GB, half of this machine's RAM.
3. **Temperature 0 is near-deterministic, temperature 0.7 is not.** At 0.7, almost every run produces different text, and the subjective `urgency` field is the least stable (as low as 38% of tickets giving the same answer across 3 runs).
4. **Schema enforcement matters most for the small model that ignores formatting instructions.** Phi4-mini wrapped its JSON in markdown code fences, so strict parsing failed 100% of the time. With Ollama's schema enforcement, or with JSON extraction before validation, it reached 100% valid.
5. **Time to first token (TTFT) is dominated by prompt length, not by short chat prompts.** On short prompts TTFT is 30-90 ms for all models. On a ~2,000-token prompt it is 1.8 s (Llama), 2.1 s (Phi4-mini) and 5.5 s (Mistral).

## Phase 1: Inference performance

Method: streaming API; 1 discarded warm-up run per model; 5 timed runs per prompt; `temperature=0`; output capped at 256 tokens so runs are comparable. TTFT is timed client-side from request to first non-empty token. Tokens/sec is `eval_count / eval_duration` as reported by Ollama. Code: `src/benchmark.py`.

| Model | Prompt | TTFT (s) | Total latency (s) | Tokens/sec |
|---|---|---|---|---|
| llama3.2:3b | short | 0.035 | 0.154 | 66.9 |
| | medium | 0.034 | 3.654 | 58.9 |
| | long (capped) | 0.034 | 4.449 | 58.0 |
| phi4-mini | short | 0.031 | 0.177 | 54.6 |
| | medium | 0.031 | 3.899 | 48.1 |
| | long (capped) | 0.090 | 5.425 | 48.0 |
| mistral:7b | short | 0.052 | 0.302 | 32.0 |
| | medium | 0.053 | 4.695 | 28.4 |
| | long (capped) | 0.079 | 9.260 | 27.9 |

Standard deviation of tokens/sec across runs was 0.2-1.6. Note: tokens/sec on very short answers (a few tokens) is noisy and inflated, so use the 150+ token rows.

**Interpretation.** Token generation is limited by memory bandwidth: every token requires reading all the model weights, so a model with roughly twice the bytes generates at roughly half the speed. This is also why quantization speeds models up (Phase 4).

## Phase 2: Structured output and determinism

Task: classify support tickets into a Pydantic schema (`category`, `urgency` 1-5, `summary`, `needs_human`). 8 tickets x 3 runs x 2 temperatures x 2 modes x 3 models. Code: `src/structured.py`, `src/field_variance.py`.

- **Enforced mode:** the JSON schema is passed to Ollama's `format` option.
- **Prompt-only mode:** the schema is described in the prompt only.
- **Validation and retry:** output is validated with Pydantic. On failure the model is shown its invalid output plus the error and reprompted **once**; a second failure is recorded as `failed` without crashing.

**Validity**

| Model | Enforced | Prompt-only (strict parse) | Prompt-only (with JSON extraction) |
|---|---|---|---|
| llama3.2:3b | 100% | 100% | n/a |
| mistral:7b | 100% | 100% | n/a |
| phi4-mini | 100% | **0%** | **100%** |

Phi4-mini's JSON was correct but wrapped in ` ```json ` fences. A small extraction step (take text between the first `{` and last `}`), followed by strict Pydantic validation, fixed it. Limitation: no output ever needed the retry to succeed, so the retry's *rescue* path is untested; only the failure path was exercised.

**Variance (3 runs per ticket)**

Average number of distinct outputs per ticket (1.0 = identical every run, 3.0 = all different):

| Model | Mode | Temp 0 | Temp 0.7 |
|---|---|---|---|
| llama3.2:3b | enforced | 1.00 | 2.75 |
| | prompt-only | 1.00 | 2.50 |
| mistral:7b | enforced | 1.12 | 2.62 |
| | prompt-only | 1.12 | 2.25 |
| phi4-mini | enforced | 1.00 | 2.75 |
| | prompt-only (extracted) | 1.00 | 2.62 |

Fraction of tickets where a field was identical across all 3 runs (enforced mode):

| Model | Temp | category | urgency | needs_human |
|---|---|---|---|---|
| llama3.2:3b | 0 | 1.00 | 1.00 | 1.00 |
| | 0.7 | 0.88 | 0.50 | 0.75 |
| mistral:7b | 0 | 0.88 | 1.00 | 1.00 |
| | 0.7 | 1.00 | 0.88 | 1.00 |
| phi4-mini | 0 | 1.00 | 1.00 | 1.00 |
| | 0.7 | 1.00 | 0.88 | 0.88 |

**Interpretation.** Temperature 0.7 changes decisions, not only wording: the subjective `urgency` score wobbles most. Even at temperature 0, Mistral changed a category on one ticket, so greedy decoding is not guaranteed bit-identical. For classification pipelines, use temperature 0 plus schema enforcement. Caveat: only 8 tickets x 3 runs, so these are indicative, not statistically strong.

## Phase 3: Model comparison

30 prompts (10 knowledge, 10 reasoning/math, 5 extraction, 5 instruction-following) plus a ~2,000-token long-context retrieval prompt. Scored automatically with regular expressions (`src/test_prompts.py`); temperature 0. Code: `src/compare_models.py`.

| Model | Accuracy (30) | Extraction | Reasoning | Instruction | Knowledge | Long-context TTFT | Memory |
|---|---|---|---|---|---|---|---|
| phi4-mini | **30/30** | 1.0 | 1.0 | 1.0 | 1.0 | 2.07 s | 3.10 GB |
| llama3.2:3b | 27/30 | 0.8 | 0.8 | 1.0 | 1.0 | 1.77 s | 2.56 GB |
| mistral:7b | 27/30 | 0.8 | 0.9 | 0.8 | 1.0 | 5.52 s | 4.96 GB |

All three found the secret code in the long prompt. Real errors: Llama failed 2 arithmetic prompts and refused to extract an email address; Mistral failed 1 arithmetic prompt, 1 extraction prompt, and answered "Affirmative." instead of the one word requested. Memory is the size Ollama reports for the loaded model.

**Interpretation.** Phi4-mini is the best accuracy-per-resource trade here; Mistral 7B is the slowest, the largest, and not more accurate on this test. Caveats: with 30 prompts, one prompt is 3.3 points, so Llama vs Mistral is a tie; the test is easy; regex scoring can mark correct answers wrong (I corrected two cases by loosening patterns). Short-answer tokens/sec from this run is not used, because it is noisy.

## Phase 4: Quantization study

Each model at Q4_K_M, Q5_K_M and Q8_0 (FP16 of Mistral, ~14.5 GB, does not fit in 16 GB). Same 30 prompts at temperature 0, context pinned to 4096; speed measured over 5 runs of a 256-token generation. `same_as_Q8` is the fraction of answers identical to that model's Q8 answer. Code: `src/quant_study.py`.

| Model | Quant | Accuracy | same_as_Q8 | Tok/s | Memory (GB) |
|---|---|---|---|---|---|
| llama3.2:3b | Q4_K_M | 0.90 | 0.93 | 58.7 | 2.56 |
| | Q5_K_M | 0.90 | 0.93 | 52.6 | 2.86 |
| | Q8_0 | 0.93 | 1.00 | 35.9 | 3.96 |
| phi4-mini | Q4_K_M | 1.00 | 0.90 | 46.2 | 3.10 |
| | Q5_K_M* | 0.97 | 0.97 | 42.6 | 2.98 |
| | Q8_0 | 0.97 | 1.00 | 30.0 | 4.69 |
| mistral:7b-instruct | Q4_K_M | 0.90 | 0.87 | 27.8 | 4.96 |
| | Q5_K_M | 0.87 | 0.93 | 21.2 | 5.70 |
| | Q8_0 | 0.90 | 1.00 | 17.2 | 8.22 |

\* Community-uploaded GGUF (`sam860/phi4-mini:3.8b-Q5_K_M`), because no official Q5 exists on Ollama; treat this row with caution.

![Speed by quantization](results/speed_by_quant.png)
![Memory by quantization](results/memory_by_quant.png)
![Speed vs memory](results/tradeoff.png)

**Interpretation.**
- Q4 to Q8 costs about 1.5-1.6x in speed for all three models and adds 50-65% memory, consistent with a memory-bandwidth-limited workload.
- Accuracy differences between variants (0.87-1.00, i.e. 1-3 prompts) are within noise on this test set. Q4_K_M gives the best speed and memory with no measurable accuracy loss here.
- Mistral Q5 is 24% slower than Q4 although its file is only about 15% larger; I did not investigate why.
- `same_as_Q8` of 0.87-0.97 for Q4/Q5 shows small wording drift even where answers stay correct.

## Privacy, latency and cost

- **Privacy:** inference runs on-device through `localhost`; no prompt or output leaves the machine. I verified this by repeating the smoke test with Wi-Fi off. This suits sensitive inputs (internal documents, customer data) that cannot be sent to a third-party API.
- **Latency:** no network round trip and no queueing. Typical short-prompt TTFT is 30-90 ms. The trade-off is lower throughput than server GPUs, and long prompts are slow to process on the 7B model (5.5 s for ~2,000 tokens).
- **Cost:** no per-token fees; the cost is the hardware you already own plus electricity (not measured here). The constraint is capacity: 16 GB limits you to roughly 7B models at Q4/Q5, or 3-4B models at any quantization, and one model at a time.

## Limitations

- Small test sets (30 prompts, 8 tickets); accuracy differences of 1-3 prompts are not significant.
- Regex scoring is approximate and can misjudge correct answers.
- One machine, one runtime (Ollama); results may not transfer to other hardware or llama.cpp/MLX.
- The Phase 3 Mistral is Ollama's default `mistral:7b` (newer version); the Phase 4 Mistral uses the older `instruct` tags for all three quant levels so the comparison is like-for-like.
- Retry rescue path not exercised; Phi4-mini Q5 is a community upload.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b && ollama pull phi4-mini && ollama pull mistral:7b
python src/benchmark.py          # phase 1
python src/structured.py         # phase 2
python src/field_variance.py
python src/compare_models.py     # phase 3
python src/quant_study.py        # phase 4 (needs the extra quantized tags)
python src/make_charts.py
```

Raw data and summaries are in `results/`.
