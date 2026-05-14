"""E10: MLP-neuron pre-activation probe.

Each MLP neuron i has a strictly univariate post-activation as a function
of its scalar pre-activation:

    pre_i = W_fc[i, :] · x + b_fc[i]   (a single scalar, definitionally 1-D)
    post_i = GELU(pre_i)

So per-neuron pre→post is GELU by construction. We expect EML to recover
GELU. This validates the recipe on a known answer.

The more scientifically valuable question:
    - Are there feature directions d in the residual-stream space
      (other than the natural basis) where 1-D structure shows up?

We test this two ways:
  (a) random unit directions d, project the residual stream, compute
      target = LN(x) projected on d (i.e., a 1-D function of (d·x)).
  (b) PCA directions of LN_input vs LN_output: principal components
      that explain the most variance.

For each direction, fit (d·x → d·LN(x)) with the EML pipeline and compare
to per-neuron MLP results.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e3_layernorm_dyt import load_gpt2, CALIBRATION_TEXTS
from e6_full_codebook_ln import build_full_codebook, GRID_LO, GRID_HI
from e7_ln_ablation import fit_per_channel_eml


DEVICE = torch.device("cpu")


@torch.no_grad()
def collect_mlp_pre_post(model, tok, layer_idx: int, token_limit: int = 4000):
    """Capture (pre, post) of MLP at layer `layer_idx`.

    pre = c_fc(ln_2(x)) before activation, shape (B, T, 4*H)
    post = act(pre), shape (B, T, 4*H)

    GPT-2's MLP is `c_fc → activation → c_proj → dropout`. We want pre and
    post of the activation. For NewGELU vs GELU vs ReLU there's a single
    activation function in mlp.act.
    """
    blk = model.transformer.h[layer_idx]
    captured = {"pre": [], "post": []}

    def hook_pre(mod, inputs):
        captured["pre"].append(inputs[0].detach().reshape(-1, inputs[0].shape[-1]))

    def hook_post(mod, inputs, output):
        captured["post"].append(output.detach().reshape(-1, output.shape[-1]))

    h_pre = blk.mlp.act.register_forward_pre_hook(hook_pre)
    h_post = blk.mlp.act.register_forward_hook(hook_post)
    try:
        n = 0
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
            model(ids)
            n += ids.shape[-1]
            if n >= token_limit:
                break
    finally:
        h_pre.remove()
        h_post.remove()
    pre = torch.cat(captured["pre"], dim=0)
    post = torch.cat(captured["post"], dim=0)
    return pre, post


@torch.no_grad()
def collect_residual_at_ln(model, tok, layer_idx: int, ln_kind: str = "ln_1", token_limit: int = 4000):
    """Capture pre-LN residual stream and post-LN output."""
    if ln_kind == "ln_1":
        ln = model.transformer.h[layer_idx].ln_1
    elif ln_kind == "ln_2":
        ln = model.transformer.h[layer_idx].ln_2
    else:
        raise ValueError(ln_kind)
    captured = {"in": [], "out": []}

    def hook(mod, inputs, output):
        captured["in"].append(inputs[0].detach().reshape(-1, inputs[0].shape[-1]))
        captured["out"].append(output.detach().reshape(-1, output.shape[-1]))

    h = ln.register_forward_hook(hook)
    try:
        n = 0
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
            model(ids)
            n += ids.shape[-1]
            if n >= token_limit:
                break
    finally:
        h.remove()
    X = torch.cat(captured["in"], dim=0)
    Y = torch.cat(captured["out"], dim=0)
    return X, Y


def main():
    out_path = ROOT.parent / "results" / "e10_mlp_neuron.tsv"
    json_path = ROOT.parent / "results" / "e10_mlp_neuron.json"
    out_path.parent.mkdir(exist_ok=True)

    print("loading gpt-2 small…")
    model, tok = load_gpt2()
    model.eval()

    print("Building depth-4 codebook…")
    codebook, grid = build_full_codebook(max_depth=4)
    print(f"  {len(codebook)} entries")

    rows = ["probe_kind\tlayer\tn_dims\ttest_mse_min\tmedian\tmax\tn_below_0.01"]
    summaries = []

    # === Part A: MLP-neuron pre→post (should recover GELU)
    # Subsample to 128 neurons per layer for tractability (3072 is too slow).
    rng_sub = torch.Generator().manual_seed(0)
    for layer_idx in [0, 6, 11]:
        pre, post = collect_mlp_pre_post(model, tok, layer_idx, token_limit=4000)
        H = pre.shape[1]
        if H > 128:
            idx = torch.randperm(H, generator=rng_sub)[:128]
            pre = pre[:, idx]
            post = post[:, idx]
        print(f"  L{layer_idx} MLP: pre {pre.shape}, post {post.shape}")
        # Fit per-neuron (column). pre = X, post = Y.
        t0 = time.time()
        fits = fit_per_channel_eml(pre, post, codebook, grid, slopes=(0.5, 1.0, 2.0, 4.0))
        n_fitted = sum(1 for f in fits if f is not None)
        mses = sorted([f["test_mse"] for f in fits if f is not None])
        if mses:
            below = sum(1 for m in mses if m < 0.01)
            row = f"mlp_pre_post\tL{layer_idx}\t{n_fitted}\t{mses[0]:.2e}\t{mses[len(mses)//2]:.2e}\t{mses[-1]:.2e}\t{below}/{n_fitted}"
            print(f"    fit {n_fitted} dims in {time.time()-t0:.1f}s, MSE [min={mses[0]:.2e} med={mses[len(mses)//2]:.2e} max={mses[-1]:.2e}], below_0.01: {below}/{n_fitted}", flush=True)
        else:
            row = f"mlp_pre_post\tL{layer_idx}\t0\t-\t-\t-\t0/0"
        rows.append(row)
        summaries.append(dict(probe="mlp_pre_post", layer=layer_idx, n=n_fitted, mses=mses[:200]))

    # === Part B: random unit directions on LN residual ===
    # For each LN at L0/L6/L11, take 32 random directions, project (X·d, Y·d),
    # fit EML. Are 1-D directions in residual stream EML-recoverable?
    rng = torch.Generator().manual_seed(0)
    for layer_idx, ln_kind in [(0, "ln_1"), (6, "ln_1"), (11, "ln_1")]:
        X, Y = collect_residual_at_ln(model, tok, layer_idx, ln_kind=ln_kind, token_limit=4000)
        H = X.shape[1]
        n_dirs = 32
        # Random directions on the unit sphere.
        D = torch.randn(H, n_dirs, generator=rng)
        D = D / D.norm(dim=0, keepdim=True)
        XD = X @ D       # (T, n_dirs)
        YD = Y @ D       # (T, n_dirs)
        t0 = time.time()
        fits = fit_per_channel_eml(XD, YD, codebook, grid, slopes=(0.5, 1.0, 2.0, 4.0))
        n_fitted = sum(1 for f in fits if f is not None)
        mses = sorted([f["test_mse"] for f in fits if f is not None])
        if mses:
            below = sum(1 for m in mses if m < 0.01)
            row = f"residual_random\tL{layer_idx}.{ln_kind}\t{n_fitted}\t{mses[0]:.2e}\t{mses[len(mses)//2]:.2e}\t{mses[-1]:.2e}\t{below}/{n_fitted}"
            print(f"  L{layer_idx}.{ln_kind} random dirs (n={n_dirs}): fit in {time.time()-t0:.1f}s, MSE [min={mses[0]:.2e} med={mses[len(mses)//2]:.2e} max={mses[-1]:.2e}], below_0.01: {below}/{n_fitted}", flush=True)
        else:
            row = f"residual_random\tL{layer_idx}.{ln_kind}\t0\t-\t-\t-\t0/0"
        rows.append(row)
        summaries.append(dict(probe="residual_random", layer=layer_idx, ln_kind=ln_kind, n=n_fitted, mses=mses[:200]))

    # === Part C: PCA directions ===
    for layer_idx, ln_kind in [(0, "ln_1"), (6, "ln_1"), (11, "ln_1")]:
        X, Y = collect_residual_at_ln(model, tok, layer_idx, ln_kind=ln_kind, token_limit=4000)
        # PCA on Y (output of LN).
        Y_centered = Y - Y.mean(dim=0, keepdim=True)
        # Use SVD to get principal directions
        U, S, Vt = torch.linalg.svd(Y_centered, full_matrices=False)
        n_pcs = 16
        D = Vt[:n_pcs].T        # (H, n_pcs)
        XD = X @ D
        YD = Y @ D
        t0 = time.time()
        fits = fit_per_channel_eml(XD, YD, codebook, grid, slopes=(0.5, 1.0, 2.0, 4.0))
        n_fitted = sum(1 for f in fits if f is not None)
        mses = sorted([f["test_mse"] for f in fits if f is not None])
        if mses:
            below = sum(1 for m in mses if m < 0.01)
            row = f"residual_pca\tL{layer_idx}.{ln_kind}\t{n_fitted}\t{mses[0]:.2e}\t{mses[len(mses)//2]:.2e}\t{mses[-1]:.2e}\t{below}/{n_fitted}"
            print(f"  L{layer_idx}.{ln_kind} PCA dirs (n={n_pcs}): fit in {time.time()-t0:.1f}s, MSE [min={mses[0]:.2e} med={mses[len(mses)//2]:.2e} max={mses[-1]:.2e}], below_0.01: {below}/{n_fitted}", flush=True)
        else:
            row = f"residual_pca\tL{layer_idx}.{ln_kind}\t0\t-\t-\t-\t0/0"
        rows.append(row)
        summaries.append(dict(probe="residual_pca", layer=layer_idx, ln_kind=ln_kind, n=n_fitted, mses=mses[:200]))

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(json_path, "w") as fh:
        json.dump(summaries, fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
