"""E6: re-probe LayerNorm channels with the FULL depth-≤4 codebook
(1959 entries) via per-entry affine LSQ fit.

For each (LN, channel):
  1. Get (x_c, y_c) pairs from LN I/O.
  2. Normalize x_c to [-3, 3]-ish (median, std), normalize y_c to unit std.
  3. For each codebook entry T:
       Compute z = T(grid). Then fit y_c ≈ w * z(a*x_norm + b) + c via:
         - grid-search affine (a, b) is expensive; instead use the simpler
           form y_c ≈ w * T(x_norm) + c (i.e., no inner affine on x; only
           outer affine on output). LSQ closed form.
  4. Pick the entry with lowest test_mse → strongest single-form match.

This is much cheaper than gradient training and directly answers: with the
full depth-4 codebook (no inner-affine flexibility), what fraction of LN
channels admit a single-tree closed form?

The "no inner-affine" simplification means we don't get the (a1, b1, a2, b2)
flexibility from E3's Tier A. To partially compensate we add 4 grid-search
slopes per channel (a ∈ {0.5, 1, 2, 4}) on the normalized x.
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

from eml_core import naive_eml
from e3_layernorm_dyt import (
    load_gpt2, collect_layernorm_io, per_channel_univariate_R2,
    normalize_to_unit, split_train_test,
)


GRID_LO, GRID_HI, N_GRID = -3.0, 3.0, 256
MAX_ABS = 50.0
QUANTIZATION = 1e-5


def quantize_key(values: Tensor):
    return tuple((values / QUANTIZATION).round().long().tolist())


def build_full_codebook(max_depth=4):
    """Return list of (tree_repr, grid_values) for unique evaluations
    at depth ≤ max_depth with leaves {1, x}."""
    grid = torch.linspace(GRID_LO, GRID_HI, N_GRID, dtype=torch.float64)
    one = torch.ones_like(grid)
    unique = {}

    def add(values, repr_str):
        if not torch.isfinite(values).all() or values.abs().max().item() > MAX_ABS:
            return
        key = quantize_key(values)
        if key not in unique:
            unique[key] = (values.clone(), repr_str)

    add(one, "1")
    add(grid, "x")
    for d in range(1, max_depth + 1):
        snap = list(unique.items())
        for k_l, (v_l, r_l) in snap:
            for k_r, (v_r, r_r) in snap:
                add(naive_eml(v_l, v_r), f"eml({r_l},{r_r})")
    items = list(unique.values())
    return items, grid


def interp_at(grid: Tensor, values: Tensor, x_query: Tensor) -> Tensor:
    """Linear interpolate values (defined on grid) at x_query points."""
    x_query = x_query.clamp(grid[0].item(), grid[-1].item())
    n = grid.shape[0]
    u = (x_query - grid[0]) / (grid[-1] - grid[0]) * (n - 1)
    i0 = u.floor().long().clamp(0, n - 2)
    t = u - i0.to(u.dtype)
    return values[i0] * (1 - t) + values[i0 + 1] * t


def best_codebook_match(
    x_norm: Tensor, y_norm: Tensor, x_te: Tensor, y_te: Tensor,
    codebook, grid,
    slopes=(1.0,),
):
    """For each entry T in codebook and each slope a, fit y ≈ w * T(a*x) + c
    via closed-form LSQ on training set; track best test_mse."""
    best = None
    for slope in slopes:
        x_tr_scaled = (slope * x_norm).clamp(GRID_LO, GRID_HI).to(torch.float64)
        x_te_scaled = (slope * x_te).clamp(GRID_LO, GRID_HI).to(torch.float64)
        for values, repr_str in codebook:
            z_tr = interp_at(grid, values, x_tr_scaled)
            z_te = interp_at(grid, values, x_te_scaled)
            # closed-form (w, c)
            ones = torch.ones_like(z_tr)
            A = torch.stack([z_tr, ones], dim=1)
            try:
                sol = torch.linalg.lstsq(A, y_norm.unsqueeze(1).to(torch.float64)).solution.squeeze(-1)
            except Exception:
                continue
            if not torch.isfinite(sol).all():
                continue
            w, c = float(sol[0].item()), float(sol[1].item())
            pred_te = w * z_te + c
            te_mse = float(((pred_te - y_te.to(torch.float64)) ** 2).mean().item())
            if best is None or te_mse < best["test_mse"]:
                best = dict(test_mse=te_mse, slope=slope, w=w, c=c, repr=repr_str)
    return best


def main():
    out_path = ROOT.parent / "results" / "e6_full_codebook_ln.tsv"
    out_path.parent.mkdir(exist_ok=True)

    print("Building depth-4 codebook…")
    t0 = time.time()
    codebook, grid = build_full_codebook(max_depth=4)
    print(f"  {len(codebook)} entries in {time.time()-t0:.1f}s")

    print("Loading GPT-2 small…")
    model, tok = load_gpt2()

    rows = []
    header = (
        "ln_id\tn_probed\tstrong<0.01\tstrong<0.05\tbest_channel\tbest_test_mse\tbest_form"
    )
    print(header)
    rows.append(header)

    SLOPES = (0.5, 1.0, 2.0, 4.0)
    TOP_K = 16  # more channels per LN now that the per-channel snap is fast.
    probes = [(i, "ln_1") for i in [0, 6, 11]] + [(0, "ln_f")]

    summaries = []
    for layer_idx, ln_kind in probes:
        ln_id = f"L{layer_idx}.{ln_kind}"
        t0 = time.time()
        X, Y = collect_layernorm_io(model, tok, layer_idx, ln_kind=ln_kind, token_limit=6000)
        r2 = per_channel_univariate_R2(X, Y)
        top = torch.argsort(r2, descending=True)[:TOP_K]

        per_channel = []
        for c in top.tolist():
            x_c, y_c = X[:, c], Y[:, c]
            if x_c.std().item() < 1e-6 or y_c.std().item() < 1e-6:
                continue
            xn, yn, _ = normalize_to_unit(x_c, y_c)
            x_tr, y_tr, x_te, y_te = split_train_test(xn, yn, frac_test=0.25)
            best = best_codebook_match(x_tr, y_tr, x_te, y_te, codebook, grid, slopes=SLOPES)
            if best is None:
                continue
            per_channel.append(dict(
                channel=int(c), r2=float(r2[c].item()),
                test_mse=best["test_mse"], slope=best["slope"],
                w=best["w"], c=best["c"], form=best["repr"],
            ))

        n_strong_001 = sum(1 for r in per_channel if r["test_mse"] < 0.01)
        n_strong_005 = sum(1 for r in per_channel if r["test_mse"] < 0.05)
        best_ch = min(per_channel, key=lambda r: r["test_mse"]) if per_channel else None
        if best_ch:
            bf = best_ch["form"][:60] + "…" if len(best_ch["form"]) > 60 else best_ch["form"]
            best_str = (
                f"c={best_ch['channel']} mse={best_ch['test_mse']:.2e} "
                f"a={best_ch['slope']} w={best_ch['w']:.2g} c={best_ch['c']:.2g} {bf}"
            )
        else:
            best_str = "no probes"
        dt = time.time() - t0
        if best_ch:
            row = (
                f"{ln_id}\t{len(per_channel)}\t{n_strong_001}\t{n_strong_005}\t"
                f"{best_ch['channel']}\t{best_ch['test_mse']:.2e}\t{best_str}"
            )
        else:
            row = f"{ln_id}\t0\t0\t0\t-\t-\t-"
        print(row, flush=True)
        rows.append(row)
        summaries.append(dict(ln_id=ln_id, per_channel=per_channel, runtime_s=dt))

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    json_path = ROOT.parent / "results" / "e6_full_codebook_ln.json"
    with open(json_path, "w") as fh:
        json.dump(summaries, fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
