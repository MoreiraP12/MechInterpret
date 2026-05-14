"""Plot the per-distribution curves for the 4 probed models."""
import json
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

data = json.load(open("/Users/pedro/Desktop/eml_v2/results/e20_data_robust.json"))
by_mm_dist = defaultdict(lambda: defaultdict(dict))
for r in data:
    by_mm_dist[r["model"]][r["distribution"]][r["module"]] = r


def curve(rows_dict):
    """rows_dict is module -> row; return (layers, fracs) with final at end."""
    by_layer = {}
    final = None
    for mod, row in rows_dict.items():
        L = row["layer"]
        if L >= 0:
            if "ln1" in mod or "input_layernorm" in mod or "ln_1" in mod or mod.endswith(".norm"):
                if L not in by_layer:
                    by_layer[L] = row["frac_r2_0_9"]
        elif L == -1:
            final = row["frac_r2_0_9"]
    layers = sorted(by_layer.keys())
    xs = list(layers)
    ys = [by_layer[L] for L in xs]
    if final is not None:
        xs.append(max(xs) + 1 if xs else 0)
        ys.append(final)
    return xs, ys


models = [
    ("gpt2", "GPT-2 small (attention)"),
    ("EleutherAI/pythia-160m", "Pythia-160m (attention, parallel)"),
    ("state-spaces/mamba-130m-hf", "Mamba-130m (state-space)"),
    ("RWKV/rwkv-4-169m-pile", "RWKV-169m (linear-attn RNN)"),
]
distributions = ["prose", "code", "math"]
colors = {"prose": "C0", "code": "C1", "math": "C2"}

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ax, (model_name, title) in zip(axes.flatten(), models):
    if model_name not in by_mm_dist:
        continue
    for dist in distributions:
        if dist not in by_mm_dist[model_name]:
            continue
        xs, ys = curve(by_mm_dist[model_name][dist])
        if not xs:
            continue
        ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.5,
                color=colors[dist], label=dist)
    ax.set_title(title)
    ax.set_xlabel("layer index (final norm at end)")
    ax.set_ylabel("frac r²>0.9")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.9, color="grey", linestyle=":", linewidth=0.7)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

fig.suptitle(
    "E20: per-channel univariate fraction across depth, by calibration distribution\n"
    "The 'U-shape' is prose-specific: code and math preserve axis-alignment.",
    fontsize=11,
)
fig.tight_layout()
out = Path("/Users/pedro/Desktop/eml_v2/results/e20_distribution_robustness.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
