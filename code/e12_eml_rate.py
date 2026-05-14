"""E12: EML approximation rate (numerical theoretical study).

For canonical 1-D targets, compute the best codebook MSE at each depth
D ∈ {0, 1, 2, 3, 4} after affine reparameterization on input (slope grid)
and output (LSQ on w, c). Fit a scaling law

    log MSE(D) ≈ α − β · D   ⇒   MSE(D) ≈ exp(α) · 2^{-β · log2(e) · D}

If β > 0 we have exponential decay; if β ≈ 0 the codebook saturates at
a particular accuracy and adding depth doesn't help.

Targets: tanh, sigmoid, GELU, sin, cos, gauss, x², linear (slope=2 +
offset). Each target has a ground-truth shape we know.

Also: equivalence-class quotient — cluster the depth-4 catalog (1959
unique grid evals) by output-affine equivalence (w·z + c). The number
of unique equivalence classes is the "fundamental shape" count.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eml_core import naive_eml
from e6_full_codebook_ln import build_full_codebook, GRID_LO, GRID_HI


def fit_best_match(
    target_fn, codebook, grid, slopes=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    domain_lo=-3.0, domain_hi=3.0,
):
    """For target_fn evaluated on grid in [domain_lo, domain_hi], find best
    codebook entry × slope × LSQ(w, c) match. Returns (best_mse, best_form_str)."""
    target_grid = torch.linspace(domain_lo, domain_hi, 256, dtype=torch.float64)
    y = target_fn(target_grid)
    grid_d = grid.to(torch.float64)
    n_g = grid_d.shape[0]
    K = len(codebook)
    T_stack = torch.stack([v for v, r in codebook]).to(torch.float64)

    best = None
    for slope in slopes:
        x_scaled = (slope * target_grid).clamp(GRID_LO, GRID_HI)
        u = (x_scaled - grid_d[0]) / (grid_d[-1] - grid_d[0]) * (n_g - 1)
        i0 = u.floor().long().clamp(0, n_g - 2)
        t = u - i0.to(u.dtype)
        i0_exp = i0.unsqueeze(0).expand(K, -1)
        T0 = torch.gather(T_stack, 1, i0_exp)
        T1 = torch.gather(T_stack, 1, (i0_exp + 1).clamp(max=n_g - 1))
        z = T0 * (1 - t) + T1 * t  # (K, n_target)

        # 2x2 normal eqs per entry
        n_t = z.shape[1]
        sum1 = torch.full((K,), float(n_t), dtype=z.dtype)
        sumz = z.sum(dim=1)
        sumzz = (z * z).sum(dim=1)
        sumy = y.sum().expand(K)
        sumyz = (z * y).sum(dim=1)
        det = sumzz * sum1 - sumz * sumz
        mask = det.abs() > 1e-30
        w = torch.zeros(K, dtype=z.dtype)
        b = torch.zeros(K, dtype=z.dtype)
        w[mask] = (sum1[mask] * sumyz[mask] - sumz[mask] * sumy[mask]) / det[mask]
        b[mask] = (sumzz[mask] * sumy[mask] - sumz[mask] * sumyz[mask]) / det[mask]
        pred = w.unsqueeze(1) * z + b.unsqueeze(1)
        mse = ((pred - y) ** 2).mean(dim=1)
        bad = ~torch.isfinite(mse) | ~mask
        mse[bad] = float("inf")
        idx = int(mse.argmin().item())
        m = float(mse[idx].item())
        if best is None or m < best[0]:
            best = (m, codebook[idx][1], slope, float(w[idx].item()), float(b[idx].item()))
    return best


TARGETS = {
    "tanh":     lambda x: torch.tanh(x),
    "sigmoid":  lambda x: torch.sigmoid(x),
    "gelu":     lambda x: 0.5 * x * (1 + torch.erf(x / 2 ** 0.5)),
    "sin":      lambda x: torch.sin(x),
    "cos":      lambda x: torch.cos(x),
    "gauss":    lambda x: torch.exp(-(x * x) / 2.0),
    "x_sq":     lambda x: x * x,
    "linear2":  lambda x: 2.0 * x + 0.5,
    "abs":      lambda x: torch.abs(x),
    "lorentz":  lambda x: 1.0 / (1.0 + x * x),
}


def equivalence_class_quotient(codebook):
    """Cluster codebook entries by output-affine equivalence (w·z + c).

    Two entries z1, z2 are equivalent if there exist (w, c) such that
    z2 ≈ w·z1 + c. We test this by checking whether their centered/normed
    profiles are equal (or negated).
    """
    grid_evals = torch.stack([v for v, r in codebook]).to(torch.float64)
    n = grid_evals.shape[0]
    # Skip constant rows (zero variance).
    var = grid_evals.var(dim=1)
    constant = var < 1e-12
    n_const = int(constant.sum().item())

    valid = ~constant
    valid_idx = valid.nonzero(as_tuple=True)[0]
    profiles = grid_evals[valid_idx]
    profiles = (profiles - profiles.mean(dim=1, keepdim=True))
    profiles = profiles / profiles.std(dim=1, keepdim=True)

    # Quantize to deduplicate (also handle sign-flip equivalence).
    q1 = (profiles * 1e3).round().long()
    q2 = (-profiles * 1e3).round().long()
    keys = set()
    for i in range(profiles.shape[0]):
        k1 = tuple(q1[i].tolist())
        k2 = tuple(q2[i].tolist())
        if k1 in keys or k2 in keys:
            continue
        keys.add(k1)
    return dict(
        total_entries=n,
        n_constants=n_const,
        n_nonconstant_unique_classes=len(keys),
    )


def main():
    out_rate = ROOT.parent / "results" / "e12_rate.tsv"
    out_quot = ROOT.parent / "results" / "e12_quotient.json"
    out_rate.parent.mkdir(exist_ok=True)

    # Approximation rate per depth
    rows = ["target\tD=0\tD=1\tD=2\tD=3\tD=4\tform_at_D=4"]
    for tgt_name, tgt_fn in TARGETS.items():
        line = [tgt_name]
        form_d4 = ""
        for D in [0, 1, 2, 3, 4]:
            t0 = time.time()
            cb, grid = build_full_codebook(max_depth=D)
            best = fit_best_match(tgt_fn, cb, grid)
            line.append(f"{best[0]:.3e}")
            if D == 4:
                form_d4 = best[1][:80]
            print(f"  {tgt_name} D={D}: |C|={len(cb)} best_mse={best[0]:.3e} form={best[1][:50]}", flush=True)
        line.append(form_d4)
        rows.append("\t".join(line))

    with open(out_rate, "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # Equivalence-class quotient
    print("\nQuotienting depth-4 catalog by output-affine equivalence…")
    cb4, grid = build_full_codebook(max_depth=4)
    quot = equivalence_class_quotient(cb4)
    print(f"  total entries: {quot['total_entries']}")
    print(f"  constants: {quot['n_constants']}")
    print(f"  unique non-constant equiv classes: {quot['n_nonconstant_unique_classes']}")
    with open(out_quot, "w") as fh:
        json.dump(quot, fh, indent=2)
    print(f"\nresults: {out_rate}, {out_quot}")


if __name__ == "__main__":
    main()
