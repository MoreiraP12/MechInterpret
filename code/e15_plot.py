"""Plot the U-shape curves from E15 — one figure per architecture family."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

results = json.load(open("/Users/pedro/Desktop/eml_v2/results/e15_full_norm_curves.json"))

def curve(rows):
    """Return (layer_indices, frac_r2_0_9) for the per-layer input_layernorm
    plus a final_norm point appended at the end."""
    by_layer = {}
    final = None
    for row in rows:
        L = row["layer"]
        pos = row["position"]
        if pos == "pre_attn":
            by_layer[L] = row["frac_r2_0_9"]
        elif pos == "model_final":
            final = row["frac_r2_0_9"]
    layers = sorted(by_layer.keys())
    if -1 in layers:
        layers.remove(-1)
    xs = list(layers)
    ys = [by_layer[L] for L in layers]
    if final is not None:
        xs.append(max(xs) + 1 if xs else 0)
        ys.append(final)
    return xs, ys


groups = {
    "GPT-2 (seq+LN)": [
        ("gpt2", "C0"),
        ("gpt2-medium", "C0"),
        ("distilgpt2", "C0"),
    ],
    "OPT (seq+LN)": [
        ("facebook/opt-125m", "C1"),
        ("facebook/opt-350m", "C1"),
    ],
    "Pythia (parallel+LN)": [
        ("EleutherAI/pythia-70m", "C2"),
        ("EleutherAI/pythia-160m", "C2"),
        ("EleutherAI/pythia-410m", "C2"),
        ("EleutherAI/pythia-1b", "C2"),
    ],
    "Llama-style (seq+RMSNorm)": [
        ("HuggingFaceTB/SmolLM-135M", "C3"),
        ("HuggingFaceTB/SmolLM-360M", "C3"),
        ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "C3"),
    ],
}

fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
results_by_name = {r["model"]: r for r in results}

for ax, (group, models) in zip(axes.flatten(), groups.items()):
    for model_name, _color in models:
        if model_name not in results_by_name:
            continue
        rows = results_by_name[model_name]["rows"]
        xs, ys = curve(rows)
        if not xs:
            continue
        # Normalize x to fraction of depth
        xn = [x / max(xs) for x in xs]
        label = model_name.split("/")[-1]
        ax.plot(xn, ys, marker="o", markersize=3, linewidth=1.5, label=label)
    ax.set_title(group)
    ax.set_xlabel("depth (fraction of total layers; final norm at x=1)")
    ax.set_ylabel("r²>0.9 fraction (per-channel univariate)")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.9, color="grey", linestyle=":", linewidth=0.8)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

fig.suptitle("Per-channel univariate fraction of residual stream across depth\n"
             "(E15: 12 models, 451 norm probes)", fontsize=13)
fig.tight_layout()
out = Path("/Users/pedro/Desktop/eml_v2/results/e15_u_curves.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
