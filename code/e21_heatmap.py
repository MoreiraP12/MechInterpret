"""Heatmap of E21 trough depths: model × distribution."""
import json
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

data = json.load(open("/Users/pedro/Desktop/eml_v2/results/e21_scaled_matrix.json"))

# Compute trough depth (min r²>0.9 over layers >= 2) per (model, dist)
trough = defaultdict(lambda: defaultdict(lambda: 1.0))
for r in data:
    if r["layer"] >= 2:
        m, d = r["model"], r["distribution"]
        trough[m][d] = min(trough[m][d], r["frac_r2_0_9"])

dists = ["prose", "dialogue", "instruction", "code", "math", "multilingual"]
# Order models by prose-trough (deepest first)
models = sorted(trough.keys(), key=lambda m: trough[m]["prose"])

M = np.zeros((len(models), len(dists)))
for i, m in enumerate(models):
    for j, d in enumerate(dists):
        M[i, j] = trough[m][d]

fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(M * 100, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(dists)))
ax.set_xticklabels(dists, rotation=30, ha="right")
ax.set_yticks(range(len(models)))
ax.set_yticklabels([m.split("/")[-1] for m in models])
for i in range(len(models)):
    for j in range(len(dists)):
        ax.text(j, i, f"{int(M[i,j]*100)}", ha="center", va="center",
                fontsize=9, color="black" if M[i, j] > 0.5 else "white")
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("trough r²>0.9 (%, higher = less rotation)")
ax.set_title("E21: trough depth (min r²>0.9 across mid-network layers)\n"
             "for 18 models × 6 calibration distributions.\n"
             "Red = severe rotation; green = no rotation.")
fig.tight_layout()
out = "/Users/pedro/Desktop/eml_v2/results/e21_heatmap.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
