"""E8: chain-replace ALL 25 LayerNorms in GPT-2 small simultaneously.

Compare 6 conditions on 50 k WikiText-103 held-out tokens with bootstrap CI:

  1. orig    — original LayerNorms (baseline)
  2. eml     — per-channel best EML closed-form (our claim)
  3. shuffle — per-channel best EML from a DIFFERENT layer (control:
               "right family of shapes, wrong identification")
  4. random  — per-channel RANDOM EML codebook entry, fitted (w, c)
               (null: same algebra, random shape)
  5. linch   — per-channel best linear y = a·x + b (linear baseline)
  6. fakeln  — Heimersheim-style: y = (x − μ)/σ_avg · γ + β (cross-channel
               normalized but with fixed σ)

The CRITICAL comparison is 'eml' vs 'random'. If they're indistinguishable,
EML "recovery" is illusory.

Calibration ~5 k tokens, held-out 50 k tokens, both from WikiText-103.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn, Tensor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eml_core import naive_eml
from e3_layernorm_dyt import load_gpt2
from e6_full_codebook_ln import build_full_codebook, GRID_LO, GRID_HI
from e7_ln_ablation import (
    fit_per_channel_eml, EMLChannelMap, FakeLNLinear, LinearChannelMap,
)


DEVICE = torch.device("cpu")


def load_wikitext_tokens(tok, n_calib: int = 5000, n_eval: int = 50000):
    """Stream WikiText-103, encode, return calibration and held-out token tensors."""
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    # Concatenate all text into one stream, split into 1024-token chunks.
    all_text = "\n".join(ex["text"] for ex in ds if ex["text"].strip())
    ids = tok(all_text, return_tensors="pt", truncation=False).input_ids[0]
    # Calibration is first n_calib, eval is the next n_eval (disjoint).
    calib = ids[:n_calib]
    eval_ = ids[n_calib : n_calib + n_eval]
    return calib, eval_


def chunk_ids(ids: Tensor, max_len: int = 1024) -> List[Tensor]:
    chunks = []
    n = ids.shape[0]
    for i in range(0, n, max_len):
        ch = ids[i : i + max_len]
        if ch.shape[0] >= 2:
            chunks.append(ch)
    return chunks


@torch.no_grad()
def measure_loss_chunked(model, ids_chunks: List[Tensor]) -> Tuple[float, float]:
    """Returns (mean_loss, total_tokens)."""
    losses = []
    n_tok = 0
    for ch in ids_chunks:
        ch = ch.unsqueeze(0).to(DEVICE)
        out = model(ch, labels=ch)
        n = ch.shape[1] - 1
        losses.append(out.loss.item() * n)
        n_tok += n
    return sum(losses) / max(1, n_tok), n_tok


@torch.no_grad()
def bootstrap_ci_per_chunk_loss(
    model, ids_chunks: List[Tensor], n_boot: int = 200, seed: int = 0
):
    """Compute per-chunk losses, bootstrap mean CI."""
    per_chunk_losses = []
    per_chunk_tokens = []
    for ch in ids_chunks:
        ch_in = ch.unsqueeze(0).to(DEVICE)
        out = model(ch_in, labels=ch_in)
        per_chunk_losses.append(out.loss.item())
        per_chunk_tokens.append(ch.shape[0] - 1)
    L = torch.tensor(per_chunk_losses, dtype=torch.float64)
    W = torch.tensor(per_chunk_tokens, dtype=torch.float64)
    weighted_mean = (L * W).sum() / W.sum()
    rng = torch.Generator().manual_seed(seed)
    n = L.shape[0]
    boots = []
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=rng)
        Lb = L[idx]
        Wb = W[idx]
        boots.append(((Lb * Wb).sum() / Wb.sum()).item())
    boots = sorted(boots)
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return float(weighted_mean.item()), float(lo), float(hi), int(W.sum().item())


def collect_all_ln_io(model, tok, calib_ids: Tensor):
    """Run model on calibration, capture (X, Y) for every LN module.
    Returns dict: {ln_name: (X, Y)}.
    """
    captured: Dict[str, dict] = {}

    def make_hook(name):
        captured[name] = {"in": [], "out": []}
        def hook(mod, inputs, output):
            x_in = inputs[0].detach()
            captured[name]["in"].append(x_in.reshape(-1, x_in.shape[-1]))
            captured[name]["out"].append(output.detach().reshape(-1, output.shape[-1]))
        return hook

    handles = []
    for li, blk in enumerate(model.transformer.h):
        h1 = blk.ln_1.register_forward_hook(make_hook(f"L{li}.ln_1"))
        h2 = blk.ln_2.register_forward_hook(make_hook(f"L{li}.ln_2"))
        handles.extend([h1, h2])
    h_f = model.transformer.ln_f.register_forward_hook(make_hook("ln_f"))
    handles.append(h_f)

    try:
        with torch.no_grad():
            for ch in chunk_ids(calib_ids):
                model(ch.unsqueeze(0).to(DEVICE))
    finally:
        for h in handles:
            h.remove()

    out = {}
    for name, d in captured.items():
        X = torch.cat(d["in"], dim=0)
        Y = torch.cat(d["out"], dim=0)
        out[name] = (X, Y)
    return out


def fit_all_lns(io_dict, codebook, grid):
    """Fit EML per channel for every LN. Returns {name: fits_list}."""
    all_fits = {}
    for name, (X, Y) in io_dict.items():
        t0 = time.time()
        fits = fit_per_channel_eml(X, Y, codebook, grid, slopes=(0.5, 1.0, 2.0, 4.0))
        n_fitted = sum(1 for f in fits if f is not None)
        mses = [f["test_mse"] for f in fits if f is not None]
        med = sorted(mses)[len(mses) // 2] if mses else float("nan")
        print(f"  {name}: {n_fitted}/{len(fits)} fits in {time.time()-t0:.1f}s, median test_mse={med:.2e}", flush=True)
        all_fits[name] = fits
    return all_fits


def get_ln_module(model, name: str):
    if name == "ln_f":
        return model.transformer.ln_f
    layer = int(name.split(".")[0][1:])
    kind = name.split(".")[1]
    blk = model.transformer.h[layer]
    return getattr(blk, kind)


def set_ln_module(model, name: str, mod: nn.Module):
    if name == "ln_f":
        model.transformer.ln_f = mod
    else:
        layer = int(name.split(".")[0][1:])
        kind = name.split(".")[1]
        setattr(model.transformer.h[layer], kind, mod)


def replace_all_lns(model, replacements: Dict[str, nn.Module]) -> Dict[str, nn.Module]:
    """Swap every LN in `replacements`. Returns dict of originals."""
    originals = {}
    for name, mod in replacements.items():
        originals[name] = get_ln_module(model, name)
        set_ln_module(model, name, mod)
    return originals


def restore_all_lns(model, originals: Dict[str, nn.Module]):
    for name, orig in originals.items():
        set_ln_module(model, name, orig)


def shuffle_fits_across_lns(fits_per_ln, seed=0):
    """For each LN, replace its fits by fits from a different LN (round-robin).
    The shuffled fits have the same per-channel-statistics framework but the
    'shape' (codebook entry + slope) chosen at a different layer.
    """
    names = list(fits_per_ln.keys())
    n = len(names)
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=rng).tolist()
    # Ensure no fixed point
    while any(perm[i] == i for i in range(n)):
        perm = torch.randperm(n, generator=rng).tolist()
    out = {}
    for i, name in enumerate(names):
        donor = names[perm[i]]
        donor_fits = fits_per_ln[donor]
        # Keep this LN's per-channel x_med/x_std/y_med/y_std (else nonsense),
        # but borrow the (T_values, slope, w, c) from the donor.
        own_fits = fits_per_ln[name]
        new_fits = []
        for c, own_f in enumerate(own_fits):
            donor_f = donor_fits[c] if c < len(donor_fits) else None
            if own_f is None or donor_f is None:
                new_fits.append(own_f)
                continue
            new_fits.append(dict(
                T_values=donor_f["T_values"],
                slope=donor_f["slope"],
                w=donor_f["w"],
                c=donor_f["c"],
                test_mse=own_f["test_mse"],
                repr=donor_f["repr"],
                x_med=own_f["x_med"],
                x_std=own_f["x_std"],
                y_med=own_f["y_med"],
                y_std=own_f["y_std"],
            ))
        out[name] = new_fits
    return out


def randomize_fits(fits_per_ln, codebook, seed=0):
    """For each LN, replace each channel's snapped tree with a random codebook
    entry. Refit (w, c) by linear regression on the same calibration data.

    Returns new fits dict.
    """
    rng = torch.Generator().manual_seed(seed)
    K = len(codebook)
    out = {}
    for name, fits in fits_per_ln.items():
        new_fits = []
        for f in fits:
            if f is None:
                new_fits.append(None)
                continue
            k = int(torch.randint(0, K, (1,), generator=rng).item())
            T_vals, repr_str = codebook[k]
            new_fits.append(dict(
                T_values=T_vals, slope=f["slope"],  # keep slope
                w=f["w"], c=f["c"],  # placeholder — will refit below
                test_mse=float("nan"), repr=repr_str,
                x_med=f["x_med"], x_std=f["x_std"],
                y_med=f["y_med"], y_std=f["y_std"],
            ))
        out[name] = new_fits
    return out


def refit_wc_for_random(model, tok, calib_ids, fits_per_ln, grid):
    """Given fits with random T but unfitted (w, c), refit (w, c) per channel
    by least-squares against the actual LN I/O on calibration data.
    """
    # Re-collect IO with originals (already done before, but we need it).
    io_dict = collect_all_ln_io(model, tok, calib_ids)
    grid_d = grid.to(torch.float64)
    n_g = grid_d.shape[0]
    sx = 2.5 / 3.0

    for name, fits in fits_per_ln.items():
        X, Y = io_dict[name]
        for c, f in enumerate(fits):
            if f is None:
                continue
            xc = ((X[:, c].to(torch.float64) - f["x_med"]) / f["x_std"] * sx)
            yc = ((Y[:, c].to(torch.float64) - f["y_med"]) / f["y_std"])
            x_scaled = (f["slope"] * xc).clamp(GRID_LO, GRID_HI)
            u = (x_scaled - grid_d[0]) / (grid_d[-1] - grid_d[0]) * (n_g - 1)
            i0 = u.floor().long().clamp(0, n_g - 2)
            t = u - i0.to(u.dtype)
            T = f["T_values"].to(torch.float64)
            z = T[i0] * (1 - t) + T[(i0 + 1).clamp(max=n_g - 1)] * t
            ones = torch.ones_like(z)
            A = torch.stack([z, ones], dim=1)
            try:
                sol = torch.linalg.lstsq(A, yc.unsqueeze(1)).solution.squeeze(-1)
                w_new = float(sol[0].item())
                c_new = float(sol[1].item())
                if not (torch.isfinite(sol).all().item()):
                    w_new, c_new = 0.0, float(yc.mean().item())
            except Exception:
                w_new, c_new = 0.0, float(yc.mean().item())
            f["w"] = w_new
            f["c"] = c_new
    return fits_per_ln


def build_eml_modules(fits_per_ln, grid):
    return {name: EMLChannelMap(fits, grid) for name, fits in fits_per_ln.items()}


def build_linear_modules(io_dict):
    return {name: LinearChannelMap(X, Y) for name, (X, Y) in io_dict.items()}


def build_fakeln_modules(model, io_dict):
    """sigma_avg per LN."""
    out = {}
    for name, (X, _) in io_dict.items():
        sigma_avg = float(((X - X.mean(dim=-1, keepdim=True)).pow(2).mean(dim=-1).sqrt() + 1e-5).mean().item())
        original_ln = get_ln_module(model, name)
        out[name] = FakeLNLinear(original_ln, sigma_avg)
    return out


def main():
    out_path = ROOT.parent / "results" / "e8_chain_replace.tsv"
    out_path.parent.mkdir(exist_ok=True)
    json_path = ROOT.parent / "results" / "e8_chain_replace.json"

    print("loading gpt-2 small…")
    model, tok = load_gpt2()
    model.eval()

    print("loading WikiText-103…")
    calib_ids, eval_ids = load_wikitext_tokens(tok, n_calib=1024, n_eval=50000)
    print(f"  calib: {calib_ids.shape[0]} tokens, eval: {eval_ids.shape[0]} tokens")

    eval_chunks = chunk_ids(eval_ids, max_len=1024)
    print(f"  eval split into {len(eval_chunks)} chunks")

    print("\nBuilding depth-4 codebook…")
    codebook, grid = build_full_codebook(max_depth=4)
    print(f"  {len(codebook)} entries")

    print("\nCollecting LN I/O on calibration…")
    io_dict = collect_all_ln_io(model, tok, calib_ids)
    print(f"  captured {len(io_dict)} LayerNorms")

    print("\nFitting EML per-channel for every LN (this is the expensive step)…")
    t0 = time.time()
    fits_eml = fit_all_lns(io_dict, codebook, grid)
    print(f"  total fitting wall: {time.time()-t0:.1f}s")

    print("\nBuilding EML / shuffled-EML / random-EML / linear / fakeln modules…")
    eml_mods = build_eml_modules(fits_eml, grid)

    fits_shuffle = shuffle_fits_across_lns(fits_eml)
    shuffle_mods = build_eml_modules(fits_shuffle, grid)

    fits_random = randomize_fits(fits_eml, codebook, seed=0)
    fits_random = refit_wc_for_random(model, tok, calib_ids, fits_random, grid)
    random_mods = build_eml_modules(fits_random, grid)

    linear_mods = build_linear_modules(io_dict)
    fakeln_mods = build_fakeln_modules(model, io_dict)

    print("\nRunning all 6 conditions on held-out…")
    results = {}
    conditions: List[Tuple[str, Dict[str, nn.Module] | None]] = [
        ("orig", None),
        ("eml", eml_mods),
        ("shuffle", shuffle_mods),
        ("random", random_mods),
        ("linear", linear_mods),
        ("fakeln", fakeln_mods),
    ]
    rows = ["condition\tmean_loss\tboot_lo95\tboot_hi95\tn_tokens"]
    for cond_name, mods in conditions:
        if mods is not None:
            originals = replace_all_lns(model, mods)
        try:
            t0 = time.time()
            mean_loss, lo, hi, n_tok = bootstrap_ci_per_chunk_loss(model, eval_chunks, n_boot=200)
            dt = time.time() - t0
            row = f"{cond_name}\t{mean_loss:.4f}\t{lo:.4f}\t{hi:.4f}\t{n_tok}"
            print(f"  {cond_name}: loss={mean_loss:.4f} CI=[{lo:.4f}, {hi:.4f}] ({dt:.1f}s)", flush=True)
        finally:
            if mods is not None:
                restore_all_lns(model, originals)
        rows.append(row)
        results[cond_name] = dict(loss=mean_loss, ci_lo=lo, ci_hi=hi, n_tokens=n_tok)

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
