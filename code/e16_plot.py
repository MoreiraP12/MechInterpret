"""Overlay univariate fraction and PR/H on the same plot for E16."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

results = json.load(open("/Users/pedro/Desktop/eml_v2/results/e16_rank_curves.json"))

models = [
    ("gpt2", "GPT-2 small"),
    ("facebook/opt-125m", "OPT-125m"),
    ("EleutherAI/pythia-160m", "Pythia-160m"),
    ("EleutherAI/pythia-410m", "Pythia-410m"),
    ("HuggingFaceTB/SmolLM-135M", "SmolLM-135M"),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TinyLlama-1.1B"),
]
results_by_name = {r["model"]: r for r in results}

fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
for ax, (model_name, title) in zip(axes.flatten(), models):
    if model_name not in results_by_name:
        continue
    rows = results_by_name[model_name]["rows"]
    by_layer = {}
    final = None
    for row in rows:
        if row["position"] == "pre_attn":
            by_layer[row["layer"]] = (row["frac_r2_0_9"], row["participation_ratio_normalized"])
        elif row["position"] == "model_final":
            final = (row["frac_r2_0_9"], row["participation_ratio_normalized"])
    layers = sorted(by_layer.keys())
    if -1 in layers:
        layers.remove(-1)
    xs = list(layers)
    r2s = [by_layer[L][0] for L in xs]
    prs = [by_layer[L][1] for L in xs]
    if final is not None:
        xs.append(max(xs) + 1 if xs else 0)
        r2s.append(final[0])
        prs.append(final[1])

    ax.plot(xs, r2s, marker="o", markersize=4, label="frac r²>0.9 (per-channel univariate)", color="C0")
    ax2 = ax.twinx()
    ax2.plot(xs, prs, marker="s", markersize=3, label="PR / H (effective rank fraction)", color="C3", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("layer index (final norm at end)")
    ax.set_ylabel("frac r²>0.9", color="C0")
    ax2.set_ylabel("PR / H", color="C3")
    ax.set_ylim(-0.05, 1.05)
    ax2.set_ylim(-0.01, 0.1)
    ax.axhline(0.9, color="C0", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.grid(alpha=0.3)
    if model_name == "gpt2":
        # legend only once
        ax.legend(loc="lower left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)

fig.suptitle(
    "Residual stream structure across depth\n"
    "Blue (left axis): per-channel univariate fraction (axis-alignment)\n"
    "Red (right axis): participation ratio / H (effective dimensionality)",
    fontsize=11,
)
fig.tight_layout()
out = Path("/Users/pedro/Desktop/eml_v2/results/e16_rank_overlay.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
