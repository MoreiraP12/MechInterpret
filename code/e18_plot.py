"""Side-by-side comparison: attention transformers vs non-attention (Mamba/RWKV)."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Load all data
all_results = []
for path in [
    "/Users/pedro/Desktop/eml_v2/results/e15_full_norm_curves.json",
    "/Users/pedro/Desktop/eml_v2/results/e17_extended_scan.json",
    "/Users/pedro/Desktop/eml_v2/results/e18_non_attention.json",
]:
    all_results.extend(json.load(open(path)))


def curve(rows, position_filter=None):
    """Pull r²>0.9 across layers from rows; optionally filter by position."""
    by_layer = {}
    final = None
    for row in rows:
        L = row["layer"]
        pos = row["position"]
        # For Mamba/RWKV, the per-block norm is classified as model_final by our
        # name classifier; we still want it as a per-layer curve when L != -1.
        if position_filter and pos != position_filter:
            continue
        if L == -1:
            final = row["frac_r2_0_9"]
        else:
            if L not in by_layer:
                by_layer[L] = row["frac_r2_0_9"]
    layers = sorted(by_layer.keys())
    xs = list(layers)
    ys = [by_layer[L] for L in xs]
    if final is not None:
        xs.append(max(xs) + 1 if xs else 0)
        ys.append(final)
    return xs, ys


def by_model_curve(model_name):
    for r in all_results:
        if r["model"] == model_name:
            # For RWKV: pick ln1 of each block (named differently)
            if "rwkv" in model_name.lower():
                # Just take all norms in order, group by layer
                by_layer = {}
                final = None
                for row in r["rows"]:
                    if "ln1" in row["module"]:
                        L = int(row["module"].split("blocks.")[1].split(".")[0])
                        by_layer[L] = row["frac_r2_0_9"]
                    elif "ln_out" in row["module"]:
                        final = row["frac_r2_0_9"]
                layers = sorted(by_layer.keys())
                xs = list(layers)
                ys = [by_layer[L] for L in xs]
                if final is not None:
                    xs.append(max(xs) + 1 if xs else 0)
                    ys.append(final)
                return xs, ys
            return curve(r["rows"])
    return None, None


attention_models = [
    "gpt2", "gpt2-medium",
    "facebook/opt-125m", "facebook/opt-350m",
    "EleutherAI/pythia-70m", "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m", "EleutherAI/pythia-1b", "EleutherAI/pythia-1.4b",
    "HuggingFaceTB/SmolLM-135M", "HuggingFaceTB/SmolLM-360M", "HuggingFaceTB/SmolLM2-135M",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "microsoft/phi-1_5", "Qwen/Qwen2.5-0.5B",
    "bigscience/bloom-560m", "stabilityai/stablelm-3b-4e1t", "allenai/OLMo-1B-hf",
]
non_attention_models = [
    "state-spaces/mamba-130m-hf",
    "state-spaces/mamba-370m-hf",
    "state-spaces/mamba-790m-hf",
    "RWKV/rwkv-4-169m-pile",
    "RWKV/rwkv-4-430m-pile",
]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

for m in attention_models:
    xs, ys = by_model_curve(m)
    if not xs:
        continue
    xn = [x / max(max(xs), 1) for x in xs]
    label = m.split("/")[-1]
    ax1.plot(xn, ys, marker="o", markersize=2.5, linewidth=1.0, alpha=0.65, label=label)
ax1.set_title(f"Attention transformers (n={len(attention_models)})\n3-phase U-shape: embed → compute → readout")
ax1.set_xlabel("relative depth (final norm at x=1)")
ax1.set_ylabel("frac r²>0.9 (per-channel univariate)")
ax1.set_ylim(-0.05, 1.05)
ax1.axhline(0.9, color="grey", linestyle=":", linewidth=0.7)
ax1.grid(alpha=0.3)
ax1.legend(loc="lower right", fontsize=7, ncol=2)

for m in non_attention_models:
    xs, ys = by_model_curve(m)
    if not xs:
        continue
    xn = [x / max(max(xs), 1) for x in xs]
    label = m.split("/")[-1]
    ax2.plot(xn, ys, marker="o", markersize=3, linewidth=1.3, alpha=0.85, label=label)
ax2.set_title(f"Non-attention models (Mamba, RWKV; n={len(non_attention_models)})\n"
              "Inverted: long flat → late drop → no recovery")
ax2.set_xlabel("relative depth (final norm at x=1)")
ax2.set_ylim(-0.05, 1.05)
ax2.axhline(0.9, color="grey", linestyle=":", linewidth=0.7)
ax2.grid(alpha=0.3)
ax2.legend(loc="lower left", fontsize=8)

fig.suptitle("E15+E17+E18: per-channel univariate fraction across depth\n"
             "Attention places the rotation in the MIDDLE; non-attention places it at the END.",
             fontsize=11)
fig.tight_layout()
out = Path("/Users/pedro/Desktop/eml_v2/results/e18_attention_vs_not.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
