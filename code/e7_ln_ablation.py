"""E7: GPT-2 LayerNorm ablation with EML-snap closed forms.

For one LayerNorm (default: layer 0 ln_1), fit a per-channel EML form via
the E6 full-codebook LSQ search, then replace LN's forward with a per-
channel function `y_c = w_c * T_c(slope_c * x_c) + c_c`. Measure next-
token cross-entropy on held-out calibration text.

Compare to:
  (a) original LN baseline
  (b) FakeLN-linear: y_c = (x_c - mu_c) / sigma_c * gamma_c + beta_c with
      sigma_c held at its training-data mean (Heimersheim et al. 2025
      analog).
  (c) per-channel best linear fit y_c = a_c * x_c + b_c (cheap baseline)

If EML matches LN within Δloss < 0.01, the snap is *prescriptive*: the
per-channel closed-form has captured LN's contribution to the network.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import torch
from torch import nn, Tensor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eml_core import naive_eml
from e3_layernorm_dyt import (
    load_gpt2, collect_layernorm_io, CALIBRATION_TEXTS,
)
from e6_full_codebook_ln import (
    build_full_codebook, interp_at, GRID_LO, GRID_HI,
    best_codebook_match,
)


DEVICE = torch.device("cpu")


@torch.no_grad()
def fit_per_channel_eml(
    X: Tensor, Y: Tensor, codebook, grid, slopes=(0.5, 1.0, 2.0, 4.0),
):
    """Vectorized fit. Stack codebook into a (K, n_grid) tensor and evaluate
    every channel against every (entry, slope) pair via a single big LSQ.

    For each channel c and (entry k, slope s), closed form is
        w, b = lstsq([z_tr, ones], y_tr)  where z_tr = T_k(slope * x_tr).

    We compute z_tr for ALL entries at once via gather, then loop entries
    to do the per-(c, k, s) 2x2 normal equation analytically (cheap).
    """
    H = X.shape[1]
    K = len(codebook)
    n_g = grid.shape[0]

    # Stack codebook values
    T_stack = torch.stack([v for v, r in codebook]).to(torch.float64)  # (K, n_g)
    grid_d = grid.to(torch.float64)

    x_med = X.median(dim=0).values.to(torch.float64)
    x_std = (X.std(dim=0) + 1e-8).to(torch.float64)
    y_med = Y.median(dim=0).values.to(torch.float64)
    y_std = (Y.std(dim=0) + 1e-8).to(torch.float64)

    fits = [None] * H
    sx = 2.5 / 3.0

    # Per-channel processing
    for c in range(H):
        if X[:, c].std().item() < 1e-6 or Y[:, c].std().item() < 1e-6:
            continue
        xc = ((X[:, c].to(torch.float64) - x_med[c]) / x_std[c] * sx)
        yc = ((Y[:, c].to(torch.float64) - y_med[c]) / y_std[c])

        n = xc.shape[0]
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(c))
        n_te = max(1, n // 4)
        tr_idx, te_idx = perm[n_te:], perm[:n_te]
        x_tr, y_tr = xc[tr_idx], yc[tr_idx]
        x_te, y_te = xc[te_idx], yc[te_idx]

        best = None
        for slope in slopes:
            x_tr_s = (slope * x_tr).clamp(GRID_LO, GRID_HI)
            x_te_s = (slope * x_te).clamp(GRID_LO, GRID_HI)
            # interp T_stack at x_tr_s, x_te_s
            u_tr = (x_tr_s - grid_d[0]) / (grid_d[-1] - grid_d[0]) * (n_g - 1)
            i0_tr = u_tr.floor().long().clamp(0, n_g - 2)
            t_tr = u_tr - i0_tr.to(u_tr.dtype)
            # gather T at i0_tr and i0_tr+1 for all K entries
            # T_stack: (K, n_g), index along dim=1 with i0_tr (n_tr,)
            n_tr = i0_tr.shape[0]
            i0_exp = i0_tr.unsqueeze(0).expand(K, -1)  # (K, n_tr)
            T0 = torch.gather(T_stack, 1, i0_exp)
            T1 = torch.gather(T_stack, 1, (i0_exp + 1).clamp(max=n_g - 1))
            z_tr = T0 * (1 - t_tr) + T1 * t_tr  # (K, n_tr)

            u_te = (x_te_s - grid_d[0]) / (grid_d[-1] - grid_d[0]) * (n_g - 1)
            i0_te = u_te.floor().long().clamp(0, n_g - 2)
            t_te = u_te - i0_te.to(u_te.dtype)
            i0_te_exp = i0_te.unsqueeze(0).expand(K, -1)
            T0_te = torch.gather(T_stack, 1, i0_te_exp)
            T1_te = torch.gather(T_stack, 1, (i0_te_exp + 1).clamp(max=n_g - 1))
            z_te = T0_te * (1 - t_te) + T1_te * t_te

            # Solve y_tr ≈ w_k * z_tr[k] + b_k  for each k via 2x2 normal eqs.
            ones_tr = torch.ones_like(z_tr[0])
            sum1 = torch.full((K,), float(n_tr), dtype=z_tr.dtype)
            sumz = z_tr.sum(dim=1)
            sumzz = (z_tr * z_tr).sum(dim=1)
            sumy = y_tr.sum().expand(K)
            sumyz = (z_tr * y_tr).sum(dim=1)
            # Solve [[sumzz, sumz], [sumz, sum1]] [w, b] = [sumyz, sumy]
            det = sumzz * sum1 - sumz * sumz
            mask = det.abs() > 1e-30
            w = torch.zeros(K, dtype=z_tr.dtype)
            b = torch.zeros(K, dtype=z_tr.dtype)
            w[mask] = (sum1[mask] * sumyz[mask] - sumz[mask] * sumy[mask]) / det[mask]
            b[mask] = (sumzz[mask] * sumy[mask] - sumz[mask] * sumyz[mask]) / det[mask]
            # Test MSE per k
            pred_te = w.unsqueeze(1) * z_te + b.unsqueeze(1)
            te_mse = ((pred_te - y_te) ** 2).mean(dim=1)
            # Set non-finite to inf
            bad = ~torch.isfinite(te_mse) | ~mask
            te_mse[bad] = float("inf")
            best_idx = int(te_mse.argmin().item())
            best_mse = float(te_mse[best_idx].item())
            if best is None or best_mse < best["test_mse"]:
                best = dict(
                    test_mse=best_mse, slope=slope,
                    w=float(w[best_idx].item()), c=float(b[best_idx].item()),
                    repr=codebook[best_idx][1],
                    T_values=codebook[best_idx][0],
                )
        if best is None:
            continue
        fits[c] = dict(
            T_values=best["T_values"], slope=best["slope"],
            w=best["w"], c=best["c"], test_mse=best["test_mse"], repr=best["repr"],
            x_med=float(x_med[c].item()), x_std=float(x_std[c].item()),
            y_med=float(y_med[c].item()), y_std=float(y_std[c].item()),
        )
    return fits


class EMLChannelMap(nn.Module):
    """Per-channel f(x) = y_med + y_std * (w * T(slope * (x - x_med)/x_std * sx) + c).

    Falls back to identity for channels with no fit (None)."""
    def __init__(self, fits, grid):
        super().__init__()
        self.fits = fits
        self.register_buffer("grid", grid.to(torch.float32))
        # Stack T_values to make forward batched. None → identity.
        H = len(fits)
        self.H = H
        # Per-channel parameters (None → 0/1 fallbacks)
        self.x_med = torch.zeros(H)
        self.x_std = torch.ones(H)
        self.y_med = torch.zeros(H)
        self.y_std = torch.ones(H)
        self.slope = torch.zeros(H)
        self.w = torch.zeros(H)
        self.c = torch.zeros(H)
        self.has_fit = torch.zeros(H, dtype=torch.bool)
        # We'll store T_values as a (H, n_grid) tensor; identity rows are
        # filled with the grid itself.
        n_grid = grid.shape[0]
        self.T = torch.zeros(H, n_grid, dtype=torch.float32)
        for c in range(H):
            f = fits[c]
            if f is None:
                # identity: y = x in normalized scale, i.e., T = grid, slope=1, w=1, c=0,
                # x_med=0, x_std=1, sx=2.5/3 (cancels out)
                self.T[c] = grid.to(torch.float32)
                self.slope[c] = 1.0
                self.w[c] = 1.0
                self.c[c] = 0.0
                self.x_med[c] = 0.0
                self.x_std[c] = 1.0
                self.y_med[c] = 0.0
                self.y_std[c] = 1.0
                self.has_fit[c] = False
            else:
                self.T[c] = f["T_values"].to(torch.float32)
                self.slope[c] = f["slope"]
                self.w[c] = f["w"]
                self.c[c] = f["c"]
                self.x_med[c] = f["x_med"]
                self.x_std[c] = f["x_std"]
                self.y_med[c] = f["y_med"]
                self.y_std[c] = f["y_std"]
                self.has_fit[c] = True
        self.sx = 2.5 / 3.0

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., H) — apply per channel
        # 1. normalize: (x - x_med) / x_std * sx
        xn = (x - self.x_med) / self.x_std * self.sx
        # 2. apply slope
        x_scaled = (self.slope * xn).clamp(GRID_LO, GRID_HI)
        # 3. interpolate per-channel T at x_scaled
        # The grid is shared; we lookup per channel from self.T (H, n_grid).
        n_grid = self.T.shape[1]
        u = (x_scaled - self.grid[0]) / (self.grid[-1] - self.grid[0]) * (n_grid - 1)
        i0 = u.floor().long().clamp(0, n_grid - 2)
        t = u - i0.to(u.dtype)
        # Gather: self.T[c, i0[..., c]]. For each channel c in last dim, look up.
        # Use index_select via gather along dim=1 of T after broadcast.
        T = self.T  # (H, n_grid)
        # x_scaled shape (..., H), i0 same. We want T[h, i0[..., h]] for each h.
        # Reshape to (B, H) then gather:
        flat_shape = x_scaled.shape
        i0_flat = i0.reshape(-1, self.H)
        t_flat = t.reshape(-1, self.H)
        # T expanded: (H, n_grid). Gather along grid dim per row:
        # For each batch b, channel h: y[b,h] = T[h, i0_flat[b,h]]*(1-t) + T[h, i0_flat[b,h]+1]*t
        idx = i0_flat.transpose(0, 1)  # (H, B)
        T_at_i0 = torch.gather(T, 1, idx).transpose(0, 1)  # (B, H)
        T_at_i1 = torch.gather(T, 1, (idx + 1).clamp(max=n_grid - 1)).transpose(0, 1)
        z = T_at_i0 * (1 - t_flat) + T_at_i1 * t_flat
        z = z.reshape(flat_shape)
        # 4. apply outer affine and de-normalize
        y_norm = self.w * z + self.c
        y = y_norm * self.y_std + self.y_med
        return y


class FakeLNLinear(nn.Module):
    """LN replacement with sigma fixed at its average value (Heimersheim 2025).

    y = (x - mu(x)) / sigma_avg * gamma + beta, sigma_avg = E_data[sigma(x)].
    """
    def __init__(self, original_ln, sigma_avg: float):
        super().__init__()
        self.weight = original_ln.weight
        self.bias = original_ln.bias
        self.eps = original_ln.eps
        self.sigma_avg = sigma_avg

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        return (x - mu) / self.sigma_avg * self.weight + self.bias


class LinearChannelMap(nn.Module):
    """y_c = a_c * x_c + b_c — per-channel best linear fit baseline."""
    def __init__(self, X: Tensor, Y: Tensor):
        super().__init__()
        H = X.shape[1]
        a = torch.zeros(H)
        b = torch.zeros(H)
        for c in range(H):
            xc, yc = X[:, c], Y[:, c]
            if xc.std().item() < 1e-6:
                a[c] = 0.0
                b[c] = yc.mean().item()
                continue
            ones = torch.ones_like(xc)
            A = torch.stack([xc, ones], dim=1)
            sol = torch.linalg.lstsq(A, yc.unsqueeze(1)).solution.squeeze(-1)
            a[c] = sol[0]
            b[c] = sol[1]
        self.a = a
        self.b = b

    def forward(self, x: Tensor) -> Tensor:
        return self.a * x + self.b


@torch.no_grad()
def measure_loss(model, tok, texts: List[str], token_limit: int = 4000) -> float:
    """Average next-token cross-entropy loss across calibration text."""
    losses = []
    n_tokens = 0
    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
        out = model(ids, labels=ids)
        losses.append(out.loss.item() * (ids.shape[-1] - 1))
        n_tokens += (ids.shape[-1] - 1)
        if n_tokens >= token_limit:
            break
    return sum(losses) / max(1, n_tokens)


def replace_ln(model, layer_idx: int, ln_kind: str, replacement: nn.Module):
    """In-place swap. Returns the original module so we can restore."""
    if ln_kind == "ln_f":
        original = model.transformer.ln_f
        model.transformer.ln_f = replacement
    elif ln_kind == "ln_1":
        original = model.transformer.h[layer_idx].ln_1
        model.transformer.h[layer_idx].ln_1 = replacement
    elif ln_kind == "ln_2":
        original = model.transformer.h[layer_idx].ln_2
        model.transformer.h[layer_idx].ln_2 = replacement
    return original


def restore_ln(model, layer_idx: int, ln_kind: str, original: nn.Module):
    if ln_kind == "ln_f":
        model.transformer.ln_f = original
    elif ln_kind == "ln_1":
        model.transformer.h[layer_idx].ln_1 = original
    elif ln_kind == "ln_2":
        model.transformer.h[layer_idx].ln_2 = original


def main():
    out_path = ROOT.parent / "results" / "e7_ln_ablation.tsv"
    out_path.parent.mkdir(exist_ok=True)

    print("loading gpt-2 small…")
    model, tok = load_gpt2()
    model.eval()

    # Calibration text: first 7 used for fitting, last 1 held out for loss measurement.
    # Held-out is a SHORT but unseen-during-fitting text so the test isn't trivial.
    fit_texts = CALIBRATION_TEXTS[:7]
    held_out = [
        "Stately, plump Buck Mulligan came from the stairhead, bearing a bowl "
        "of lather on which a mirror and a razor lay crossed. " * 4,
        "He bought a small house in the country, where he lived with his wife "
        "and two children, and grew vegetables in the garden. " * 4,
    ]

    print("Building depth-4 codebook…")
    codebook, grid = build_full_codebook(max_depth=4)
    print(f"  {len(codebook)} entries")

    rows = ["ln_id\tloss_orig\tloss_eml\tloss_linchan\tloss_fakelin\tdelta_eml\tdelta_linchan\tdelta_fakelin"]
    print(rows[0])

    PROBES = [(0, "ln_1"), (6, "ln_1"), (11, "ln_1")]
    summaries = []

    for layer_idx, ln_kind in PROBES:
        ln_id = f"L{layer_idx}.{ln_kind}"
        # Capture I/O on fit texts only.
        import e3_layernorm_dyt as e3mod
        saved_texts = e3mod.CALIBRATION_TEXTS
        e3mod.CALIBRATION_TEXTS = fit_texts
        try:
            X, Y = collect_layernorm_io(model, tok, layer_idx, ln_kind=ln_kind, token_limit=6000)
        finally:
            e3mod.CALIBRATION_TEXTS = saved_texts

        print(f"  {ln_id}: fitting {X.shape[1]} channels on {X.shape[0]} tokens…", flush=True)
        t0 = time.time()
        fits = fit_per_channel_eml(X, Y, codebook, grid)
        n_fitted = sum(1 for f in fits if f is not None)
        print(f"    {n_fitted}/{X.shape[1]} channels fitted in {time.time()-t0:.1f}s")

        mses = [f["test_mse"] for f in fits if f is not None]
        if mses:
            print(f"    per-channel test_mse: min={min(mses):.2e} median={sorted(mses)[len(mses)//2]:.2e} max={max(mses):.2e}")

        sigma_avg = float(((X - X.mean(dim=-1, keepdim=True)).pow(2).mean(dim=-1).sqrt() + 1e-5).mean().item())

        # Get the original LN module reference.
        if ln_kind == "ln_1":
            original_ln = model.transformer.h[layer_idx].ln_1
        elif ln_kind == "ln_2":
            original_ln = model.transformer.h[layer_idx].ln_2
        elif ln_kind == "ln_f":
            original_ln = model.transformer.ln_f
        else:
            raise ValueError(ln_kind)

        eml_map = EMLChannelMap(fits, grid)
        linch_map = LinearChannelMap(X, Y)
        fakelin = FakeLNLinear(original_ln, sigma_avg)

        # 1. Original LN.
        loss_orig = measure_loss(model, tok, held_out, token_limit=4000)

        # 2. EML.
        replace_ln(model, layer_idx, ln_kind, eml_map)
        loss_eml = measure_loss(model, tok, held_out, token_limit=4000)
        restore_ln(model, layer_idx, ln_kind, original_ln)

        # 3. Linear-per-channel.
        replace_ln(model, layer_idx, ln_kind, linch_map)
        loss_linchan = measure_loss(model, tok, held_out, token_limit=4000)
        restore_ln(model, layer_idx, ln_kind, original_ln)

        # 4. FakeLN-linear.
        replace_ln(model, layer_idx, ln_kind, fakelin)
        loss_fakelin = measure_loss(model, tok, held_out, token_limit=4000)
        restore_ln(model, layer_idx, ln_kind, original_ln)

        d_eml = loss_eml - loss_orig
        d_lc = loss_linchan - loss_orig
        d_fl = loss_fakelin - loss_orig
        row = (
            f"{ln_id}\t{loss_orig:.4f}\t{loss_eml:.4f}\t{loss_linchan:.4f}\t{loss_fakelin:.4f}\t"
            f"{d_eml:+.4f}\t{d_lc:+.4f}\t{d_fl:+.4f}"
        )
        print(row, flush=True)
        rows.append(row)
        summaries.append(dict(
            ln_id=ln_id, loss_orig=loss_orig, loss_eml=loss_eml,
            loss_linchan=loss_linchan, loss_fakelin=loss_fakelin,
            n_fitted=n_fitted, mean_test_mse=sum(mses) / len(mses),
        ))

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    json_path = ROOT.parent / "results" / "e7_ln_ablation.json"
    with open(json_path, "w") as fh:
        json.dump(summaries, fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
