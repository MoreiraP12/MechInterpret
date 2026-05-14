"""Combined plot of E15 + E17 — 19 models, per-layer r²>0.9 curves."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

results = []
for path in ["/Users/pedro/Desktop/eml_v2/results/e15_full_norm_curves.json",
             "/Users/pedro/Desktop/eml_v2/results/e17_extended_scan.json"]:
    results.extend(json.load(open(path)))

# Deduplicate by model name (E17 doesn't overlap E15 but safety first).
seen = set()
uniq = []
for r in results:
    if r["model"] in seen:
        continue
    seen.add(r["model"])
    uniq.append(r)

def curve(rows):
    by_layer = {}
    final = None
    for row in rows:
        L = row["layer"]
        if row["position"] == "pre_attn":
            if L not in by_layer:
                by_layer[L] = row["frac_r2_0_9"]
        elif row["position"] == "model_final":
            final = row["frac_r2_0_9"]
    layers = sorted(by_layer.keys())
    if -1 in layers:
        layers.remove(-1)
    xs = list(layers)
    ys = [by_layer[L] for L in xs]
    if final is not None:
        xs.append(max(xs) + 1 if xs else 0)
        ys.append(final)
    return xs, ys


groups = {
    "Sequential + LN":      ["gpt2", "gpt2-medium", "distilgpt2", "facebook/opt-125m",
                              "facebook/opt-350m", "bigscience/bloom-560m",
                              "stabilityai/stablelm-3b-4e1t"],
    "Parallel + LN":         ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m",
                              "EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
                              "EleutherAI/pythia-1.4b", "microsoft/phi-1_5"],
    "Sequential + RMSNorm":  ["HuggingFaceTB/SmolLM-135M", "HuggingFaceTB/SmolLM-360M",
                              "HuggingFaceTB/SmolLM2-135M",
                              "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                              "Qwen/Qwen2.5-0.5B", "allenai/OLMo-1B-hf"],
}

results_by_name = {r["model"]: r for r in uniq}

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
for ax, (group, models) in zip(axes, groups.items()):
    n_in_group = 0
    for model_name in models:
        if model_name not in results_by_name:
            continue
        rows = results_by_name[model_name]["rows"]
        xs, ys = curve(rows)
        if not xs:
            continue
        # Normalize x to fraction of depth
        xmax = max(xs) if xs else 1
        xn = [x / max(xmax, 1) for x in xs]
        label = model_name.split("/")[-1]
        ax.plot(xn, ys, marker="o", markersize=3, linewidth=1.3, alpha=0.85, label=label)
        n_in_group += 1
    ax.set_title(f"{group} (n={n_in_group})")
    ax.set_xlabel("relative depth (final norm at x=1)")
    if ax is axes[0]:
        ax.set_ylabel("frac r²>0.9 (per-channel univariate)")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.9, color="grey", linestyle=":", linewidth=0.7)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=7)

fig.suptitle("E15 + E17: per-channel univariate fraction across depth in 19 transformer models", fontsize=12)
fig.tight_layout()
out = Path("/Users/pedro/Desktop/eml_v2/results/e15_e17_combined.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
