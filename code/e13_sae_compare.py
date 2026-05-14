"""E13: SAE baseline at one LayerNorm.

Train a small top-K SAE on residual stream activations at L0.ln_1 of GPT-2
small. Compare SAE feature directions to per-channel EML snaps.

The interesting question: do SAE features correspond to natural channels
where EML recovers a clean closed form, or to mixed-channel directions
that EML misses?

This isn't a competition — SAEs and EML are answering different questions.
The comparison is whether they're complementary or redundant.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch import nn, Tensor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e3_layernorm_dyt import load_gpt2, collect_layernorm_io, per_channel_univariate_R2, normalize_to_unit, split_train_test
from e6_full_codebook_ln import build_full_codebook, best_codebook_match


class TopKSAE(nn.Module):
    """Minimal top-K SAE: encoder W_e, top-K selection on pre-activation,
    decoder W_d. y = W_d @ topK(W_e @ x + b_e) + b_d."""

    def __init__(self, dim_in: int, dim_dict: int, top_k: int = 32):
        super().__init__()
        self.W_e = nn.Linear(dim_in, dim_dict)
        self.W_d = nn.Linear(dim_dict, dim_in, bias=True)
        self.top_k = top_k
        with torch.no_grad():
            self.W_d.weight.copy_(self.W_e.weight.T)

    def encode(self, x):
        z = self.W_e(x)
        # top-K with relu
        z = torch.relu(z)
        topk_vals, topk_idx = torch.topk(z, self.top_k, dim=-1)
        z_masked = torch.zeros_like(z)
        z_masked.scatter_(-1, topk_idx, topk_vals)
        return z_masked

    def forward(self, x):
        z = self.encode(x)
        return self.W_d(z)


def train_sae(X: Tensor, dim_dict: int = 3072, top_k: int = 32, n_steps: int = 800,
              lr: float = 1e-3):
    n, dim_in = X.shape
    sae = TopKSAE(dim_in, dim_dict, top_k=top_k)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    losses = []
    for step in range(n_steps):
        perm = torch.randperm(n)[:512]
        batch = X[perm]
        opt.zero_grad()
        recon = sae(batch)
        loss = ((recon - batch) ** 2).mean()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            losses.append(loss.item())
    return sae, losses


def main():
    out_path = ROOT.parent / "results" / "e13_sae.tsv"
    json_path = ROOT.parent / "results" / "e13_sae.json"
    out_path.parent.mkdir(exist_ok=True)

    print("loading gpt-2 small…")
    model, tok = load_gpt2()
    model.eval()

    print("collecting LN_1 of layer 0 I/O…")
    import e3_layernorm_dyt as e3mod
    # Increase calibration text count for more SAE training data.
    extended_texts = e3mod.CALIBRATION_TEXTS * 6
    e3mod.CALIBRATION_TEXTS = extended_texts
    try:
        X, Y = collect_layernorm_io(model, tok, 0, ln_kind="ln_1", token_limit=12000)
    finally:
        e3mod.CALIBRATION_TEXTS = extended_texts[:len(extended_texts)//6]
    print(f"  X {X.shape}, Y {Y.shape}")

    # Train SAE on the post-LN representation (Y).
    print("training SAE (dim_dict=3072, top-K=32, 800 steps)…")
    t0 = time.time()
    sae, losses = train_sae(Y, dim_dict=3072, top_k=32, n_steps=800)
    print(f"  trained in {time.time()-t0:.1f}s, final loss {losses[-1]:.4f}")

    # Check reconstruction quality.
    with torch.no_grad():
        recon = sae(Y)
        recon_mse = ((recon - Y) ** 2).mean().item()
        recon_r2 = 1 - recon_mse / Y.var().item()
    print(f"  reconstruction MSE: {recon_mse:.4f}  R²: {recon_r2:.3f}")

    # Build depth-4 codebook for EML comparison.
    codebook, grid = build_full_codebook(max_depth=4)
    print(f"depth-4 codebook: {len(codebook)} entries")

    # Pick top-K most active SAE features (across all tokens) for analysis.
    K_features = 32
    with torch.no_grad():
        encs = sae.encode(Y)  # (T, dim_dict)
        feature_activity = (encs > 0).float().mean(dim=0)  # frac of tokens activated
        top_features = torch.argsort(feature_activity, descending=True)[:K_features]
    print(f"\ntop-{K_features} SAE features by activation frequency:")

    rows = ["feature_idx\tact_freq\tunivariate_r²\teml_test_mse\tbest_form"]
    results = []
    for f in top_features.tolist():
        # Each SAE feature has a direction in residual space = W_e weight row.
        # Project Y onto this direction; project X onto it.
        d_e = sae.W_e.weight[f].detach()
        d_e = d_e / (d_e.norm() + 1e-9)
        x_proj = X @ d_e  # (T,)
        y_proj = Y @ d_e

        # univariate r² on the projected dimension
        x_c = x_proj - x_proj.mean()
        y_c = y_proj - y_proj.mean()
        r2 = float(((x_c * y_c).sum() / (x_c.pow(2).sum().sqrt() * y_c.pow(2).sum().sqrt() + 1e-12)).pow(2).item())

        if x_proj.std().item() < 1e-6 or y_proj.std().item() < 1e-6:
            continue
        xn, yn, _ = normalize_to_unit(x_proj, y_proj)
        x_tr, y_tr, x_te, y_te = split_train_test(xn, yn, frac_test=0.25)
        b = best_codebook_match(x_tr, y_tr, x_te, y_te, codebook, grid, slopes=(0.5, 1.0, 2.0, 4.0))
        if b is None:
            continue
        form = b["repr"][:60] + ("…" if len(b["repr"]) > 60 else "")
        act_freq = float(feature_activity[f].item())
        row = f"{f}\t{act_freq:.3f}\t{r2:.3f}\t{b['test_mse']:.2e}\t{form}"
        print(f"  f={f:4d} act_freq={act_freq:.3f} r²={r2:.3f} test_mse={b['test_mse']:.2e} {form}", flush=True)
        rows.append(row)
        results.append(dict(
            feature=int(f), act_freq=act_freq, r2=r2,
            test_mse=b["test_mse"], form=b["repr"],
        ))

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(json_path, "w") as fh:
        json.dump(dict(recon_mse=recon_mse, recon_r2=recon_r2, features=results), fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
