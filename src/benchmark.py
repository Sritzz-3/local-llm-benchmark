import time
import ollama
import pandas as pd

MODELS = ["llama3.2:3b", "phi4-mini", "mistral:7b"]
PROMPTS = {
    "short": "What is the capital of France? Answer in one sentence.",
    "medium": "Explain how a hash table works in about 150 words.",
    "long": "Explain how neural networks learn, covering the forward pass, "
            "loss, backpropagation and gradient descent.",
}
RUNS = 5
MAX_TOKENS = 256  # cap output length so runs are comparable


def run_once(model, prompt):
    start = time.perf_counter()
    ttft = None
    final = None
    stream = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        options={"temperature": 0, "num_predict": MAX_TOKENS},
    )
    for chunk in stream:
        if ttft is None and chunk.message.content:
            ttft = time.perf_counter() - start
        if chunk.done:
            final = chunk
    total = time.perf_counter() - start
    return {
        "ttft_s": ttft,
        "total_latency_s": total,
        "tokens": final.eval_count,
        "tokens_per_sec": final.eval_count / (final.eval_duration / 1e9),
    }


rows = []
for model in MODELS:
    print(f"\nWarming up {model}...")
    run_once(model, "Hello")  # discarded
    for name, prompt in PROMPTS.items():
        for i in range(RUNS):
            result = run_once(model, prompt)
            result.update({"model": model, "prompt": name, "run": i + 1})
            rows.append(result)
            print(f"{model} | {name} | run {i+1} | "
                  f"{result['tokens_per_sec']:.1f} tok/s")

df = pd.DataFrame(rows)
df.to_csv("results/phase1_raw.csv", index=False)

summary = df.groupby(["model", "prompt"])[
    ["ttft_s", "total_latency_s", "tokens_per_sec"]
].agg(["mean", "std"]).round(3)
summary.to_csv("results/phase1_summary.csv")
print("\n", summary)