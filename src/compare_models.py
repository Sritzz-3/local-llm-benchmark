import re
import time
import ollama
import pandas as pd
from test_prompts import PROMPTS, make_long_prompt

MODELS = ["llama3.2:3b", "phi4-mini", "mistral:7b"]
LONG_RUNS = 3


def run_once(model, prompt):
    start = time.perf_counter()
    ttft, final, text = None, None, ""
    stream = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        options={"temperature": 0, "num_predict": 300, "num_ctx": 4096},
    )
    for chunk in stream:
        if ttft is None and chunk.message.content:
            ttft = time.perf_counter() - start
        text += chunk.message.content
        if chunk.done:
            final = chunk
    return {
        "response": text.strip(),
        "ttft_s": ttft,
        "total_s": time.perf_counter() - start,
        "prompt_tokens": final.prompt_eval_count,
        "tokens_per_sec": final.eval_count / (final.eval_duration / 1e9),
    }


def memory_gb(model):
    for m in ollama.ps().models:
        if m.model.startswith(model):
            return round(m.size / 1e9, 2)
    return None


rows = []
for model in MODELS:
    print(f"\n=== {model} ===")
    run_once(model, "Hello")  # warm-up, discarded
    for p in PROMPTS:
        r = run_once(model, p["q"])
        flags = 0 if p.get("cs") else re.I
        r["correct"] = bool(re.search(p["pat"], r["response"].strip(), flags))
        r.update({"model": model, "id": p["id"], "cat": p["cat"]})
        rows.append(r)
        print(p["id"], "OK " if r["correct"] else "BAD", r["response"][:50])
    for i in range(LONG_RUNS):
        r = run_once(model, make_long_prompt(i))
        r["correct"] = "PINEAPPLE-42" in r["response"]
        r.update({"model": model, "id": f"long{i+1}", "cat": "long_context"})
        rows.append(r)
        print("long", i + 1, f"ttft={r['ttft_s']:.2f}s", r["response"][:30])
    mem = memory_gb(model)
    for r in rows:
        if r["model"] == model:
            r["memory_gb"] = mem
    ollama.generate(model=model, prompt="", keep_alive=0)  # unload

df = pd.DataFrame(rows)
df.to_csv("results/phase3_raw.csv", index=False)

acc = df.pivot_table(index="model", columns="cat", values="correct", aggfunc="mean").round(2)
acc["overall_30"] = df[df.cat != "long_context"].groupby("model")["correct"].mean().round(2)
short = df[df.cat != "long_context"]
speed = short.groupby("model")[["tokens_per_sec", "ttft_s"]].mean().round(3)
long_ttft = df[df.cat == "long_context"].groupby("model")["ttft_s"].mean().round(2).rename("long_ttft_s")
mem = df.groupby("model")["memory_gb"].first()
summary = acc.join(speed).join(long_ttft).join(mem)
summary.to_csv("results/phase3_summary.csv")
print("\n", summary.to_string())