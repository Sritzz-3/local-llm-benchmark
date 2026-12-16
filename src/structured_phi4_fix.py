import ollama
import pandas as pd
from enum import Enum
from pydantic import BaseModel, Field, ValidationError

def clean(text):
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end != -1 else text

MODELS = ["phi4-mini"]
TEMPS = [0, 0.7]
MODES = ["prompt_only"]
RUNS = 3

TICKETS = [
    "I was charged twice for my subscription this month, please refund one.",
    "The app crashes every time I open the settings page on Android.",
    "I forgot my password and the reset email never arrives.",
    "Do you offer a student discount?",
    "URGENT: our whole team cannot log in and we have a demo in 1 hour!",
    "Please update the billing address on my invoice.",
    "The export to CSV button does nothing when I click it.",
    "I want to delete my account and all my data.",
]

SYSTEM = (
    "You classify customer support tickets. Reply with JSON only, using keys: "
    "category (one of billing, technical, account, other), "
    "urgency (integer 1-5), summary (short string), needs_human (true/false)."
)


class Category(str, Enum):
    billing = "billing"
    technical = "technical"
    account = "account"
    other = "other"


class Ticket(BaseModel):
    category: Category
    urgency: int = Field(ge=1, le=5)
    summary: str = Field(min_length=5, max_length=200)
    needs_human: bool


def call_model(model, messages, temp, enforce):
    response = ollama.chat(
        model=model,
        messages=messages,
        format=Ticket.model_json_schema() if enforce else None,
        options={"temperature": temp, "num_predict": 200},
    )
    return response.message.content.strip()


def classify(model, text, temp, enforce):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    raw = call_model(model, messages, temp, enforce)
    try:
        Ticket.model_validate_json(clean(raw))
        return raw, "ok_first_try"
    except ValidationError as e:
        error = str(e)[:500]

    # one retry: show the model its bad output and the error
    messages += [
        {"role": "assistant", "content": raw},
        {"role": "user", "content": f"That was invalid: {error}\n"
                                     "Reply again with ONLY valid JSON."},
    ]
    raw2 = call_model(model, messages, temp, enforce)
    try:
        Ticket.model_validate_json(clean(raw2))
        return raw2, "ok_after_retry"
    except ValidationError:
        return raw2, "failed"  # graceful failure: recorded, no crash


rows = []
for model in MODELS:
    for mode in MODES:
        for temp in TEMPS:
            print(f"{model} | {mode} | temp={temp}")
            for ticket in TICKETS:
                for run in range(RUNS):
                    output, status = classify(model, ticket, temp, mode == "enforced")
                    rows.append({
                        "model": model, "mode": mode, "temp": temp,
                        "ticket": ticket, "run": run + 1,
                        "status": status, "output": output,
                    })

df = pd.DataFrame(rows)
df.to_csv("results/phase2b_phi4_raw.csv", index=False)

keys = ["model", "mode", "temp"]
status = (df.groupby(keys)["status"].value_counts(normalize=True)
            .unstack(fill_value=0).round(2))
uniq = (df.groupby(keys + ["ticket"])["output"].nunique()
          .groupby(keys).mean().round(2)
          .rename("avg_unique_outputs_per_ticket"))
summary = status.join(uniq)
summary.to_csv("results/phase2b_phi4_summary.csv")
print("\n", summary)