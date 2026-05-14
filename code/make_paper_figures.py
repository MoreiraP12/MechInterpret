"""Generate publication-quality figures for the workshop paper.

Outputs to /Users/pedro/Desktop/eml_v2/figures/ — both .pdf (vector) and .png (300 dpi).
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# Style
mpl.rcParams.update({
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = Path("/Users/pedro/Desktop/eml_v2")
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


def short_name(m: str) -> str:
    s = m.split("/")[-1]
    return (s.replace("-Chat-v1.0", "")
             .replace("EleutherAI-", "")
             .replace("HuggingFaceTB-", "")
             .replace("facebook-", "")
             .replace("bigscience-", "")
             .replace("microsoft-", "")
             .replace("state-spaces-", "")
             .replace("allenai-", "")
             .replace("Qwen-", "")
             .replace("RWKV-", ""))


# ----------------------------- FIG 1 -----------------------------------------

def fig1_u_curves():
    """Per-layer r²>0.9 curves: attention transformers (left) vs non-attention (right)."""
    e15 = json.load(open(RES / "e15_full_norm_curves.json"))   # list of {model, rows}
    e18 = json.load(open(RES / "e18_non_attention.json"))      # list of {model, rows}
    e21 = json.load(open(RES / "e21_scaled_matrix.json"))      # flat list (model, dist, ...)

    def _fix_rwkv_layer(rows):
        """RWKV module names are 'rwkv.blocks.N.lnX' — pull N out manually."""
        out = []
        for r in rows:
            r2 = dict(r)
            mod = r.get("module", "")
            if r.get("layer", -1) < 0 and "blocks." in mod:
                try:
                    L = int(mod.split("blocks.")[1].split(".")[0])
                    r2["layer"] = L
                except (ValueError, IndexError):
                    pass
            out.append(r2)
        return out

    rows_for_model = {}
    for entry in e15 + e18:
        rows_for_model[entry["model"]] = _fix_rwkv_layer(entry["rows"])
    # Fallback for models not in e15/e18 — pull prose rows from e21
    e21_by_model = defaultdict(list)
    for r in e21:
        if r.get("distribution") == "prose":
            e21_by_model[r["model"]].append(r)
    for m, rs in e21_by_model.items():
        if m not in rows_for_model:
            rows_for_model[m] = rs

    ATTN_MODELS = [
        "gpt2",
        "facebook/opt-125m",
        "EleutherAI/pythia-160m",
        "EleutherAI/pythia-410m",
        "HuggingFaceTB/SmolLM-135M",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]
    NONATT_MODELS = [
        "state-spaces/mamba-130m-hf",
        "state-spaces/mamba-370m-hf",
        "RWKV/rwkv-4-169m-pile",
        "RWKV/rwkv-4-430m-pile",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    cmap_attn = plt.cm.viridis(np.linspace(0.10, 0.85, len(ATTN_MODELS)))
    cmap_non = plt.cm.plasma(np.linspace(0.15, 0.75, len(NONATT_MODELS)))

    for ax, models, colors, title in [
        (axes[0], ATTN_MODELS, cmap_attn, "Attention transformers"),
        (axes[1], NONATT_MODELS, cmap_non, "Non-attention (Mamba, RWKV)"),
    ]:
        for color, m in zip(colors, models):
            rows = rows_for_model.get(m, [])
            rows = [r for r in rows if r.get("layer", -1) >= 0]
            if not rows:
                continue
            layers = sorted({r["layer"] for r in rows})
            n_layers = max(layers) + 1 if layers else 0
            depths = np.array(layers) / max(1, n_layers - 1)
            fracs = []
            for L in layers:
                fs = [r["frac_r2_0_9"] for r in rows if r["layer"] == L]
                fracs.append(np.mean(fs))
            ax.plot(depths, np.array(fracs) * 100, "-o", color=color,
                    label=short_name(m), markersize=4, linewidth=1.8, alpha=0.92)
        ax.set_xlabel("Relative depth")
        ax.set_title(title)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-2, 102)
        ax.axhline(50, color="gray", linewidth=0.6, linestyle=":", alpha=0.6)
        ax.legend(loc="lower center", ncol=2, framealpha=0.92, fontsize=8.5)
    axes[0].set_ylabel(r"% of channels with $r^2 > 0.9$")

    fig.suptitle("Per-channel univariate $r^2$ along network depth (prose calibration)",
                 fontsize=12.5, y=1.02)
    save(fig, "fig1_u_curves")


# ----------------------------- FIG 2 -----------------------------------------

def fig2_heatmap():
    """18×6 trough-depth heatmap, model × calibration distribution."""
    data = json.load(open(RES / "e21_scaled_matrix.json"))

    # Fix RWKV layer parsing
    for r in data:
        if r.get("layer", -1) < 0 and "blocks." in r.get("module", ""):
            try:
                r["layer"] = int(r["module"].split("blocks.")[1].split(".")[0])
            except (ValueError, IndexError):
                pass

    by_md = defaultdict(list)
    for r in data:
        by_md[(r["model"], r["distribution"])].append(r)

    models = sorted({r["model"] for r in data})
    dists = ["prose", "code", "math", "dialogue", "instruction", "multilingual"]

    # Compute trough depth per (model, dist) = MIN frac_r²>0.9 across layers (excluding L0/L1)
    M = np.zeros((len(models), len(dists)))
    for i, m in enumerate(models):
        for j, d in enumerate(dists):
            rows = by_md.get((m, d), [])
            valid = [r["frac_r2_0_9"] for r in rows
                     if r.get("layer", -1) >= 2]
            M[i, j] = min(valid) if valid else np.nan

    # sort models by mean trough across distributions, ascending (deepest trough first)
    order = np.argsort(np.nanmean(M, axis=1))
    models_s = [models[k] for k in order]
    M_s = M[order]

    fig, ax = plt.subplots(figsize=(6.5, 8.0))
    im = ax.imshow(M_s * 100, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(dists)))
    ax.set_xticklabels(dists, rotation=30, ha="right")
    ax.set_yticks(range(len(models_s)))
    ax.set_yticklabels([short_name(m) for m in models_s])
    ax.grid(False)
    # annotate cells
    for i in range(M_s.shape[0]):
        for j in range(M_s.shape[1]):
            v = M_s[i, j] * 100
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}",
                        ha="center", va="center", fontsize=8,
                        color="black" if v > 60 else "white")
    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label(r"min $r^2 > 0.9$ across layers (%)", rotation=90)
    ax.set_title("Trough depth by model × calibration distribution")
    save(fig, "fig2_heatmap")


# ----------------------------- FIG 3 -----------------------------------------

def fig3_position():
    """Per-position fraction r²>0.9 at trough layer for 4 representative models."""
    data = json.load(open(RES / "e26_position_curve.json"))

    # Pick: SmolLM (BOS), TinyLlama (BOS), Pythia (distributed), OPT (distributed)
    WANT = {
        "HuggingFaceTB/SmolLM-135M": "SmolLM-135M",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "TinyLlama-1.1B",
        "EleutherAI/pythia-160m": "pythia-160m",
        "facebook/opt-125m": "opt-125m",
    }

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), sharey=True)

    for ax, (mkey, mname) in zip(axes, WANT.items()):
        entry = next((e for e in data if e["model"] == mkey), None)
        if entry is None:
            ax.set_title(f"{mname}\n(not in data)")
            continue
        # Pick the layer with the lowest per_pos[0] (BOS). For BOS-localized
        # models this finds the BOS-trough; for distributed-trough models
        # pos0 is also lowest so this still picks the right layer.
        # Pick the layer whose worst signal — either pos 0 OR the mean of
        # pos 1..N — is lowest. This finds BOS-localized AND
        # distributed troughs without per-model heuristics.
        best = None
        for row in entry["rows"]:
            pp = row["per_pos"]
            if row.get("layer", -1) < 0:
                continue
            v0 = pp.get("0", 1.0)
            others = [v for k, v in pp.items() if k != "0"]
            v_mean_other = sum(others) / len(others) if others else 1.0
            worst = min(v0, v_mean_other)
            if best is None or worst < best[0]:
                best = (worst, row)
        _, row = best
        pp = row["per_pos"]
        positions = sorted(int(k) for k in pp.keys())
        vals = [pp[str(p)] * 100 for p in positions]
        ax.bar(positions, vals, color="#3b6fbe", edgecolor="white", linewidth=0.4)
        # highlight position 0 (BOS). Keep at least 0.8% height so it stays visible.
        v0_display = max(vals[0], 0.8)
        ax.bar([0], [v0_display], color="#d6452a", edgecolor="white", linewidth=0.6,
               label=f"BOS pos 0 ({vals[0]:.0f}%)")
        # Layer label
        L = row.get("layer", "?")
        ax.set_xlim(-0.8, 25)
        ax.set_ylim(-2, 102)
        ax.set_xlabel("token position in sequence")
        ax.set_title(f"{mname}  —  L{L}", fontsize=10.5)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel(r"% of channels with $r^2 > 0.9$")
    fig.suptitle("Per-position decomposition of the trough", fontsize=12.5, y=1.04)
    save(fig, "fig3_position")


# ----------------------------- FIG 4 -----------------------------------------

def fig4_svd():
    """Variance spectrum at the trough + top/bottom tokens of the top-1 SVD direction."""
    e22 = json.load(open(RES / "e22_vocab_projection.json"))
    e29 = json.load(open(RES / "e29_svd_ablation.json"))

    # 2-panel: (a) spectrum  (b) token loadings
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.6], wspace=0.30)

    # ---- panel (a): variance spectrum across models ----
    ax = fig.add_subplot(gs[0, 0])
    # Use e29 top_var_frac
    seen = {}
    for r in e29:
        if r["model"] not in seen:
            seen[r["model"]] = r["top_var_frac"]
    palette = plt.cm.tab10(np.linspace(0, 1, len(seen)))
    for color, (m, sv) in zip(palette, seen.items()):
        ax.plot(range(1, len(sv) + 1), np.array(sv) * 100, "-o", color=color,
                label=short_name(m), linewidth=2, markersize=6)
    ax.set_yscale("log")
    ax.set_xlabel("SVD direction (top-5)")
    ax.set_ylabel("% of trough-layer variance explained")
    ax.set_title("(a) Spectrum of the residual stream at the trough")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)

    # ---- panel (b): token loadings table ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.set_title("(b) Top-1 SVD direction: token loadings at the trough",
                  loc="left", pad=14)

    rows_data = []
    for entry in e22:
        m = short_name(entry["model"])
        L = entry["trough_layer"]
        frac = entry["trough_frac_r2_0_9"]
        if not entry["directions"]:
            continue
        d0 = entry["directions"][0]
        top = ", ".join(t for t in d0.get("top_tokens", [])[:5])
        bot = ", ".join(t for t in d0.get("bot_tokens", [])[:5])
        rows_data.append([m, f"L{L}", f"{frac:.0%}", top, bot])

    header = ["model", "layer", "r²>.9", "top tokens (rare / junk)",
              "bottom tokens (common)"]
    table = ax2.table(
        cellText=rows_data,
        colLabels=header,
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        bbox=[0.0, 0.0, 1.0, 0.92],
        colWidths=[0.18, 0.06, 0.07, 0.38, 0.31],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    table.scale(1, 1.6)
    # Bold header, color content
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d7d7d7")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f0f0f0")
        else:
            if c == 3:  # top tokens
                cell.set_text_props(color="#7a2a17", family="monospace", fontsize=8.0)
            elif c == 4:  # bottom tokens
                cell.set_text_props(color="#19497d", family="monospace", fontsize=8.0)
            else:
                cell.set_text_props(family="monospace", fontsize=8.4)

    save(fig, "fig4_svd")


# ----------------------------- FIG 5 -----------------------------------------

def fig5_train():
    """E28 GPU training curves + final-loss / param bar chart."""
    d = json.load(open(RES / "e28_gpu_results.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2),
                             gridspec_kw={"width_ratios": [1.6, 1.0]})

    NAMES = {"baseline": "baseline (full attn, 7.98M non-emb)",
             "uaware":   "U-aware (axis-aligned L=0,1,6,7; 4.02M)",
             "smaller":  "smaller-baseline (full attn, 3.85M)"}
    COLORS = {"baseline": "#19497d", "uaware": "#d6452a", "smaller": "#3a8a3a"}

    # (a) val-loss curves
    ax = axes[0]
    for k, label in NAMES.items():
        L = np.array(d[k]["losses"])  # (n, 3): step, train, val
        ax.plot(L[:, 0], L[:, 2], "-", color=COLORS[k], label=label, linewidth=2)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss (nats)")
    ax.set_title("(a) Training curves on TinyStories (GPT-2 BPE)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(1.95, 4.5)

    # (b) final val loss vs non-emb params
    ax2 = axes[1]
    keys = ["baseline", "uaware", "smaller"]
    params = [d[k]["non_emb_params"] / 1e6 for k in keys]
    losses = [d[k]["final_val_loss"] for k in keys]
    bars = ax2.bar(range(len(keys)), losses,
                   color=[COLORS[k] for k in keys], edgecolor="white", linewidth=1)
    ax2.set_xticks(range(len(keys)))
    ax2.set_xticklabels(["baseline\n7.98M", "U-aware\n4.02M", "smaller\n3.85M"], fontsize=9)
    ax2.set_ylabel("final val loss (nats)")
    ax2.set_title("(b) U-aware loses to smaller-baseline\nat matched non-emb params")
    for i, (b, l) in enumerate(zip(bars, losses)):
        ax2.text(b.get_x() + b.get_width() / 2, l + 0.02, f"{l:.3f}",
                 ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylim(1.95, max(losses) + 0.20)
    # annotate the key gap
    ax2.annotate("", xy=(2, losses[1]), xytext=(2, losses[2]),
                 arrowprops=dict(arrowstyle="<|-|>", color="black", lw=1))
    ax2.text(2.18, (losses[1] + losses[2]) / 2,
             f"Δ = +{losses[1] - losses[2]:.3f}\nnats\n(U-aware\nworse)",
             fontsize=8.5, va="center")

    save(fig, "fig5_train")


# ----------------------------- FIG 6 -----------------------------------------

def fig6_ablation():
    """E29: grouped bar chart of Δloss across (model, K, scope, distribution)."""
    d = json.load(open(RES / "e29_svd_ablation.json"))

    models_order = []
    for r in d:
        if r["model"] not in models_order:
            models_order.append(r["model"])

    K_vals = [1, 5, 25]
    scopes = ["all", "bos", "nonbos"]
    dists = ["prose", "code", "math", "multi"]
    DIST_COLORS = {"prose": "#19497d", "code": "#d6452a",
                   "math": "#3a8a3a", "multi": "#a45cb6"}
    DIST_LABEL = {"prose": "prose", "code": "code", "math": "math", "multi": "multilingual"}

    # Build matrix: rows = (model, K, scope), cols = dist
    fig, axes = plt.subplots(len(models_order), len(K_vals),
                             figsize=(13.5, 2.9 * len(models_order)),
                             sharey="row",
                             constrained_layout=True)

    for i, m in enumerate(models_order):
        for j, K in enumerate(K_vals):
            ax = axes[i, j] if len(models_order) > 1 else axes[j]
            xs = np.arange(len(scopes))
            w = 0.20
            for k, dist in enumerate(dists):
                ys = []
                for s in scopes:
                    rec = next((r for r in d if r["model"] == m and r["K"] == K and r["scope"] == s), None)
                    ys.append(rec["delta"][dist] if rec else np.nan)
                ax.bar(xs + (k - 1.5) * w, ys, w, color=DIST_COLORS[dist],
                       label=DIST_LABEL[dist] if (i == 0 and j == 0) else None,
                       edgecolor="white", linewidth=0.5)
            ax.axhline(0, color="black", linewidth=0.6)
            ax.set_xticks(xs)
            ax.set_xticklabels(scopes)
            ax.set_title(f"{short_name(m)} — K={K}", fontsize=10)
            if j == 0:
                ax.set_ylabel(r"$\Delta$ loss (nats)")
            if i == len(models_order) - 1:
                ax.set_xlabel("position scope")
    axes[0, 0].legend(loc="upper left", fontsize=8.5, ncol=2, framealpha=0.95)
    fig.suptitle(r"SVD-direction ablation at the trough: $\Delta$ loss vs unablated baseline",
                 fontsize=13)
    save(fig, "fig6_ablation")


# ----------------------------- main -----------------------------------------

if __name__ == "__main__":
    print("=== Figure 1 ==="); fig1_u_curves()
    print("=== Figure 2 ==="); fig2_heatmap()
    print("=== Figure 3 ==="); fig3_position()
    print("=== Figure 4 ==="); fig4_svd()
    print("=== Figure 5 ==="); fig5_train()
    print("=== Figure 6 ==="); fig6_ablation()
    print(f"\nall figures in {FIG}")
