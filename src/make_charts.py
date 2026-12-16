import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("results/phase4_summary.csv")
order = ["Q4_K_M", "Q5_K_M", "Q8_0"]
families = list(df["family"].unique())


def grouped_bar(col, ylabel, title, fname):
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.25
    for i, q in enumerate(order):
        sub = df[df.quant == q].set_index("family").loc[families]
        xs = [x + i * width for x in range(len(families))]
        bars = ax.bar(xs, sub[col], width, label=q)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks([x + width for x in range(len(families))])
    ax.set_xticklabels(families)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"results/{fname}", dpi=150)
    plt.close(fig)


grouped_bar("tok_s_mean", "tokens / second", "Generation speed by quantization", "speed_by_quant.png")
grouped_bar("memory_gb", "memory (GB)", "Memory use by quantization", "memory_by_quant.png")

fig, ax = plt.subplots(figsize=(7, 5))
for fam, g in df.groupby("family"):
    ax.scatter(g.memory_gb, g.tok_s_mean, label=fam, s=60)
    for _, r in g.iterrows():
        ax.annotate(f"{r.quant}\n({r.correct:.0%})", (r.memory_gb, r.tok_s_mean),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("memory (GB)")
ax.set_ylabel("tokens / second")
ax.set_title("Speed vs memory (accuracy in brackets)")
ax.legend()
fig.tight_layout()
fig.savefig("results/tradeoff.png", dpi=150)