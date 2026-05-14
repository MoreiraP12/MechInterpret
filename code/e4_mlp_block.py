"""E4: MLP-block channel probe in pretrained GPT-2 small.

Same protocol as E3 but for MLP block I/O:
  hook the post-MLP add at h[layer].mlp output (before residual add).

Per-channel univariate-on-same-channel test, then EML snap (Tier A and B).

This tests whether the GPT-2 MLP residuals are also per-channel univariate
(unlike LayerNorm, MLPs aren't structurally constrained to be univariate
per-channel; if they ARE, that's a structural finding about how GPT-2 routes
features).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e3_layernorm_dyt import (
    load_gpt2, CALIBRATION_TEXTS, per_channel_univariate_R2,
    normalize_to_unit, split_train_test, snap_channel_tier_a, snap_channel_tier_b,
)


@torch.no_grad()
def collect_mlp_block_io(model, tok, layer_idx: int, token_limit: int = 6000):
    """Capture (input, output) of the MLP submodule at layer `layer_idx`.

    Block is `model.transformer.h[layer_idx].mlp` — input is post-ln_2,
    output is the MLP residual stream contribution (before add).
    """
    mlp = model.transformer.h[layer_idx].mlp
    captured = {"in": [], "out": []}

    def hook(module, inputs, output):
        x_in = inputs[0].detach()
        captured["in"].append(x_in.reshape(-1, x_in.shape[-1]))
        captured["out"].append(output.detach().reshape(-1, output.shape[-1]))

    h = mlp.register_forward_hook(hook)
    try:
        n_tokens = 0
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids
            model(ids)
            n_tokens += ids.shape[-1]
            if n_tokens >= token_limit:
                break
    finally:
        h.remove()
    X = torch.cat(captured["in"], dim=0)
    Y = torch.cat(captured["out"], dim=0)
    return X, Y


def run_one_layer(model, tok, layer_idx: int, top_k: int = 6):
    X, Y = collect_mlp_block_io(model, tok, layer_idx, token_limit=6000)
    r2 = per_channel_univariate_R2(X, Y)
    n_uni_high = int((r2 > 0.9).sum().item())
    n_uni_med = int((r2 > 0.5).sum().item())
    top = torch.argsort(r2, descending=True)[:top_k]

    per_channel = []
    for c in top.tolist():
        x_c = X[:, c]
        y_c = Y[:, c]
        if x_c.std().item() < 1e-6 or y_c.std().item() < 1e-6:
            continue
        xn, yn, _ = normalize_to_unit(x_c, y_c)
        x_tr, y_tr, x_te, y_te = split_train_test(xn, yn, frac_test=0.25)
        a = snap_channel_tier_a(x_tr, y_tr, x_te, y_te)
        b = snap_channel_tier_b(x_tr, y_tr, x_te, y_te)
        per_channel.append(dict(
            channel=int(c), r2=float(r2[c].item()),
            tierA_jmse=a["joint_mse"], tierA_tmse=a["test_mse"], tierA_form=a["form"],
            tierA_depth=a["depth"], tierB_tmse=b["test_mse"], tierB_form=b["snap"],
        ))

    n_strong = sum(1 for r in per_channel if r["tierA_tmse"] < 0.01)
    n_moderate = sum(1 for r in per_channel if r["tierB_tmse"] < 0.01)
    return dict(
        layer_idx=layer_idx,
        n_uni_high=n_uni_high, n_uni_med=n_uni_med,
        n_probed=len(per_channel), n_strong=n_strong, n_moderate=n_moderate,
        per_channel=per_channel,
    )


def main():
    out_path = ROOT.parent / "results" / "e4_mlp_block.tsv"
    json_path = ROOT.parent / "results" / "e4_mlp_block.json"
    out_path.parent.mkdir(exist_ok=True)

    print("loading gpt-2 small...")
    model, tok = load_gpt2()

    rows = []
    header = (
        "layer\tr2>0.9\tr2>0.5\tn_probed\ttierA<0.01\ttierB<0.01\tbest_tierB_form"
    )
    print(header)
    rows.append(header)

    summaries = []
    for layer_idx in [0, 6, 11]:
        t0 = time.time()
        res = run_one_layer(model, tok, layer_idx, top_k=6)
        best_b = min(res["per_channel"], key=lambda r: r["tierB_tmse"]) if res["per_channel"] else None
        bb = (
            f"c={best_b['channel']} r2={best_b['r2']:.3f} tmseB={best_b['tierB_tmse']:.2e} "
            f"form={best_b['tierB_form']}"
        ) if best_b else "no probes"
        row = (
            f"L{layer_idx}\t{res['n_uni_high']}\t{res['n_uni_med']}\t"
            f"{res['n_probed']}\t{res['n_strong']}\t{res['n_moderate']}\t{bb}"
        )
        print(row, flush=True)
        rows.append(row)
        summaries.append(res)

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(json_path, "w") as fh:
        json.dump(summaries, fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
