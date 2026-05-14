"""E25: causal intervention via subspace ablation.

At the trough layer of a model, project the residual stream onto the
"axis-aligned" subspace (zero out the rotated component). Replay the
rest of the forward pass. Measure perplexity / loss on:
  - prose (where the rotation is large)
  - code (where the rotation is small)
  - math (where the rotation is small)

Hypothesis: if the rotated subspace IS the prose-processing circuit,
removing it should hurt prose loss more than code/math.

The "axis-aligned subspace" is defined as the top-K natural-basis
channels (highest variance). Everything else is "rotated component."
We zero out the rotated component.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e15_full_norm_curves import (
    load_model, find_norms, layer_index_from_name,
)
import e15_full_norm_curves as e15mod
from e3_layernorm_dyt import per_channel_univariate_R2


DEVICE = torch.device("cpu")

PROSE = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago. " * 4,
    "It was the best of times. " * 4,
    "All happy families are alike. " * 4,
] * 2
CODE = [
    """def fibonacci(n):
    if n <= 1: return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
""" * 4,
    """import numpy as np
def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()
""" * 4,
] * 2
MATH = [
    r"""Theorem. For all u, v in R^n: $|\langle u, v\rangle| \leq \|u\| \|v\|$.
Proof: $\|u - tv\|^2 \geq 0$ with $t = \langle u,v\rangle/\langle v,v\rangle$.
""" * 4,
    r"""Lemma. For $1/p + 1/q = 1$: $ab \leq a^p/p + b^q/q$. Proof by Jensen.
""" * 4,
] * 2

DATA = {"prose": PROSE, "code": CODE, "math": MATH}


@torch.no_grad()
def measure_loss(model, tok, texts, max_tokens: int = 2000) -> float:
    """Cross-entropy averaged across all texts and tokens."""
    losses = []
    n_tok = 0
    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
        if ids.shape[-1] < 2:
            continue
        out = model(ids, labels=ids)
        n = ids.shape[-1] - 1
        losses.append(out.loss.item() * n)
        n_tok += n
        if n_tok >= max_tokens:
            break
    return sum(losses) / max(1, n_tok), n_tok


@torch.no_grad()
def find_trough_module(model, tok):
    """Find a norm module at the trough of the prose curve."""
    norms = find_norms(model)
    e15mod.CALIBRATION_TEXTS = PROSE
    io = e15mod.capture_all_norms(model, tok, norms, token_limit=1500)
    best = (None, None, 1.0, None, None)
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape != Y.shape or X.shape[1] < 4:
            continue
        r2 = per_channel_univariate_R2(X, Y)
        frac = float((r2 > 0.9).float().mean().item())
        L = layer_index_from_name(name)
        if L < 2 or L < 0:
            continue
        if frac < best[2]:
            # Also need top-K axis-aligned channels by variance.
            X_var = X.var(dim=0)
            best = (name, mod, frac, L, X_var)
    return best


def make_ablation_hook(top_axis_indices, ablate_rotated: bool):
    """Hook that zeroes out the rotated component.

    `ablate_rotated`: if True, keep only the top-K natural-basis channels
    (set all others to 0). If False, do the opposite (keep only the
    rotated complement).
    """
    def hook(mod, inputs, output):
        # We modify the OUTPUT of the norm — the residual stream after the
        # layer norm scaling has been applied.
        if isinstance(output, tuple):
            y = output[0]
            rest = output[1:]
            tup = True
        else:
            y = output
            rest = None
            tup = False
        if not torch.is_tensor(y):
            return output
        # y shape (B, T, H) or (T, H)
        H = y.shape[-1]
        keep = torch.zeros(H, dtype=torch.bool, device=y.device)
        keep[top_axis_indices] = True
        if ablate_rotated:
            # Keep axis-aligned channels (top variance); zero rest.
            mask = keep.float()
        else:
            mask = (~keep).float()
        # Apply mask
        new_y = y * mask
        if tup:
            return (new_y,) + rest
        return new_y
    return hook


def main():
    out_json = ROOT.parent / "results" / "e25_intervention.json"
    out_tsv = ROOT.parent / "results" / "e25_intervention.tsv"
    out_json.parent.mkdir(exist_ok=True)

    MODELS = [
        "gpt2",
        "EleutherAI/pythia-160m",
        "facebook/opt-125m",
        "HuggingFaceTB/SmolLM-135M",
    ]

    rows = [
        "model\ttrough_layer\ttrough_r²\tK_kept\tcondition\tprose_loss\tcode_loss\tmath_loss\tn_prose\tn_code\tn_math"
    ]
    all_results = []

    for m in MODELS:
        print(f"\n=== {m} ===", flush=True)
        try:
            model, tok = load_model(m)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            continue

        best = find_trough_module(model, tok)
        name, mod, frac, L, X_var = best
        if name is None:
            print(f"  no trough found")
            del model
            continue
        print(f"  trough at L{L}: {name} (r²>0.9 = {frac*100:.0f}%)", flush=True)

        # Baseline losses
        baseline = {}
        for label, texts in DATA.items():
            loss, n_tok = measure_loss(model, tok, texts, max_tokens=1500)
            baseline[label] = (loss, n_tok)
            print(f"  baseline {label}: loss={loss:.3f} ({n_tok} tokens)", flush=True)

        # Identify top-K axis-aligned channels (highest variance).
        H = X_var.shape[0]
        for K_frac in [0.05, 0.10, 0.25]:
            K = max(1, int(H * K_frac))
            top_idx = torch.topk(X_var, K).indices
            for cond_label, ablate_rotated in [("keep_axis", True), ("keep_rotated", False)]:
                # Install hook
                h = mod.register_forward_hook(
                    make_ablation_hook(top_idx, ablate_rotated)
                )
                try:
                    losses = {}
                    for label, texts in DATA.items():
                        loss, n_tok = measure_loss(model, tok, texts, max_tokens=1500)
                        losses[label] = (loss, n_tok)
                finally:
                    h.remove()
                row = (
                    f"{m}\t{L}\t{frac:.3f}\t{K}/{H} ({K_frac*100:.0f}%)\t{cond_label}\t"
                    f"{losses['prose'][0]:.3f}\t{losses['code'][0]:.3f}\t{losses['math'][0]:.3f}\t"
                    f"{losses['prose'][1]}\t{losses['code'][1]}\t{losses['math'][1]}"
                )
                print(f"  K={K} {cond_label}: prose={losses['prose'][0]:.3f} "
                      f"code={losses['code'][0]:.3f} math={losses['math'][0]:.3f}", flush=True)
                rows.append(row)
                all_results.append(dict(
                    model=m, trough_layer=L, K=K, K_frac=K_frac,
                    condition=cond_label, baseline=baseline, ablated=losses,
                ))
        del model

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
