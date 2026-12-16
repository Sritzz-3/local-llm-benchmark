import re
import ollama
import pandas as pd
from test_prompts import PROMPTS

VARIANTS = {
    "llama3.2:3b": {"Q4_K_M": "llama3.2:3b",
                    "Q5_K_M": "llama3.2:3b-instruct-q5_K_M",
                    "Q8_0": "llama3.2:3b-instruct-q8_0"},
    "phi4-mini": {"Q4_K_M": "phi4-mini",
                  "Q5_K_M": "sam860/phi4-mini:3.8b-Q5_K_M",
                  "Q8_0": "phi4-mini:3.8b-q8_0"},
    "mistral:7b": {"Q4_K_M": "mistral:7b-instruct-q4_K_M",
                   "Q5_K_M": "mistral:7b-instruct-q5_K_M",
                   "Q8_0": "mistral:7b-instruct-q8_0"},
}
SPEED_PROMPT = ("Explain how neural networks learn, covering the forward pass, "
                "loss, backpropagation and gradient descent.")
SPEED_RUNS = 5


def chat(tag, prompt, max_tokens):
    r = ollama.chat(
        model=tag,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_predict": max_tokens},
    )
    return r.message.content.strip(), r.eval_count / (r.eval_duration / 1e9)


def memory_gb(tag):
    for m in ollama.ps().models:
        if m.model.startswith(tag):
            return round(m.size / 1e9, 2)
    return None


rows, perf_rows = [], []
for family, variants in VARIANTS.items():
    for quant, tag in variants.items():
        print(f"\n=== {family} {quant} ({tag}) ===")
        chat(tag, "Hello", 5)  # warm-up
        for p in PROMPTS:
            text, _ = chat(tag, p["q"], 300)
            flags = 0 if p.get("cs") else re.I
            ok = bool(re.search(p["pat"], text, flags))
            rows.append({"family": family, "quant": quant, "id": p["id"],
                         "response": text, "correct": ok})
        speeds = [chat(tag, SPEED_PROMPT, 256)[1] for _ in range(SPEED_RUNS)]
        perf_rows.append({
            "family": family, "quant": quant,
            "tok_s_mean": pd.Series(speeds).mean(),
            "tok_s_std": pd.Series(speeds).std(),
            "memory_gb": memory_gb(tag),
        })
        print(f"  {perf_rows[-1]['tok_s_mean']:.1f} tok/s")
        ollama.generate(model=tag, prompt="", keep_alive=0)  # unload

df = pd.DataFrame(rows)
df.to_csv("results/phase4_answers.csv", index=False)

# how often does each variant give the exact same answer as Q8 (our baseline)?
base = df[df.quant == "Q8_0"].set_index(["family", "id"])["response"]
df["same_as_q8"] = [r == base[(f, i)]
                    for r, f, i in zip(df.response, df.family, df.id)]

acc = df.groupby(["family", "quant"])[["correct", "same_as_q8"]].mean().round(2)
perf = pd.DataFrame(perf_rows).set_index(["family", "quant"]).round(2)
summary = acc.join(perf)
summary.to_csv("results/phase4_summary.csv")
print("\n", summary.to_string())