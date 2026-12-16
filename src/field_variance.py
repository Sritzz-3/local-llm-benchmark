import json
import pandas as pd

df = pd.read_csv("results/phase2_raw.csv")
df = df[df.status != "failed"].reset_index(drop=True)
parsed = df["output"].apply(json.loads).apply(pd.Series)
df = pd.concat([df, parsed], axis=1)

keys = ["model", "mode", "temp", "ticket"]
result = {}
for field in ["category", "urgency", "needs_human"]:
    stable = df.groupby(keys)[field].nunique().eq(1)
    result[field + "_stable"] = (
        stable.groupby(level=["model", "mode", "temp"]).mean().round(2)
    )

out = pd.DataFrame(result)
out.to_csv("results/phase2_field_variance.csv")
print(out)