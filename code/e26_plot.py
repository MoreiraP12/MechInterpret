"""E26 plot: per-position r²>0.9 at the trough layer of each model."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

data = json.load(open("/Users/pedro/Desktop/eml_v2/results/e26_position_curve.json"))

# For each model, find the trough layer (min per-position r²) and plot per-position.
fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharey=True)
for ax, r in zip(axes.flatten(), data):
    best_layer = None
    best_min = 1.0
    for row in r["rows"]:
        if row["layer"] < 2 or not row["per_pos"]:
            continue
        fracs = list(row["per_pos"].values())
        m = min(fracs)
        if m < best_min:
            best_min = m
            best_layer = row
    if best_layer is None:
        ax.set_title(f"{r['model'].split('/')[-1]}: no trough")
        continue
    pos_keys = sorted(int(p) for p in best_layer["per_pos"].keys())
    xs = pos_keys
    ys = [best_layer["per_pos"][str(p)] for p in pos_keys]
    ax.plot(xs, ys, marker="o", markersize=3)
    ax.set_title(f"{r['model'].split('/')[-1]}\n"
                 f"trough at L{best_layer['layer']} (min={best_min*100:.0f}%)", fontsize=9)
    ax.set_xlabel("token position")
    ax.set_ylabel("frac r²>0.9")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.9, color="grey", linestyle=":", linewidth=0.7)
    ax.grid(alpha=0.3)

fig.suptitle("E26: per-token-position r²>0.9 at the trough layer of each model\n"
             "SmolLM/TinyLlama: trough is position-0 only (attention-sink).\n"
             "Pythia/OPT/Mamba: multiple non-first positions also affected.",
             fontsize=11)
fig.tight_layout()
out = Path("/Users/pedro/Desktop/eml_v2/results/e26_position_curve.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
