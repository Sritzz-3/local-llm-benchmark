import ollama

MODELS = ["llama3.2:3b", "phi4-mini", "mistral:7b"]
PROMPT = "In one sentence, what is quantization in machine learning?"

for model in MODELS:
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
    )
    print(f"\n=== {model} ===")
    print(response.message.content)
    print(f"tokens generated: {response.eval_count}")