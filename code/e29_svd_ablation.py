"""E29: SVD-direction ablation at the trough layer.

Tests whether the U-shape rotation is mechanistically load-bearing.

Where E25 failed: it zeroed natural-basis channels (top-K by variance).
But at the trough the signal is rotated OUT of the natural basis, so
that ablation hit a near-zero subspace.

E29 ablates the principal SVD directions of the residual stream at
the trough layer. Sweeps K and position-scope (all / BOS-only / non-BOS).

Predictions:
  - Load-bearing rotation: K=1 selectively hurts prose >> code/math;
    BOS-only reproduces most of the effect (for BOS-localized models).
  - Epiphenomenal: uniform hurt across distributions, or no effect.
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

from e15_full_norm_curves import load_model, find_norms, layer_index_from_name
import e15_full_norm_curves as e15mod
from e3_layernorm_dyt import per_channel_univariate_R2

DEVICE = torch.device("cpu")

PROSE = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely. " * 4,
    "It was the best of times, it was the worst of times. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
] * 2
CODE = [
    "def fibonacci(n):\n    if n <= 1: return n\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n" * 4,
    "import numpy as np\ndef softmax(x):\n    e = np.exp(x - x.max())\n    return e / e.sum()\n" * 4,
] * 2
MATH = [
    r"Theorem. For all u, v in R^n: $|\langle u, v\rangle| \leq \|u\| \|v\|$." "\n"
    r"Proof: $\|u - tv\|^2 \geq 0$ with $t = \langle u,v\rangle/\langle v,v\rangle$.\n" * 4,
    r"Lemma. For $1/p + 1/q = 1$: $ab \leq a^p/p + b^q/q$. Proof by Jensen." "\n" * 4,
] * 2
MULTI = [
    "Le temps est magnifique aujourd'hui. La vie est belle. C'est merveilleux. " * 4,
    "Buenos días, ¿cómo estás? Espero que estés bien hoy. Hace buen tiempo. " * 4,
] * 2

DATA = {"prose": PROSE, "code": CODE, "math": MATH, "multi": MULTI}


@torch.no_grad()
def measure_loss(model, tok, texts, max_tokens: int = 2000):
    losses, n_tok = [], 0
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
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
def find_trough(model, tok):
    norms = find_norms(model)
    e15mod.CALIBRATION_TEXTS = PROSE
    io = e15mod.capture_all_norms(model, tok, norms, token_limit=1500)
    best = None
    best_frac = 1.01
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape != Y.shape or X.shape[1] < 4:
            continue
        r2 = per_channel_univariate_R2(X, Y)
        frac = float((r2 > 0.9).float().mean().item())
        L = layer_index_from_name(name)
        if L < 2:  # skip very early layers (sometimes anomalous)
            continue
        if frac > 0.95:  # not a real trough
            continue
        if frac < best_frac:
            best_frac = frac
            best = (name, mod, frac, L, X)
    return best


@torch.no_grad()
def compute_svd_directions(X, K):
    """Return top-K right singular vectors V_K (H, K) and squared SVs."""
    Xc = (X - X.mean(0)).double()
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    V = Vh.T  # (H, H_or_N)
    return V[:, :K].float(), S.float()


def make_ablation_hook(V_K, scope: str):
    """Subtract projection onto V_K from the norm output at position-scope.

    scope: 'all' | 'bos' (position 0 only) | 'nonbos' (positions >= 1)
    """
    P = (V_K @ V_K.T).float()  # (H, H)

    def hook(mod, inputs, output):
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
        squeezed = False
        if y.dim() == 2:
            y = y.unsqueeze(0)
            squeezed = True
        B, T, H = y.shape
        proj = y @ P  # (B, T, H)
        if scope == "all":
            mask = torch.ones(T, device=y.device, dtype=y.dtype).view(1, T, 1)
        elif scope == "bos":
            mask = torch.zeros(T, device=y.device, dtype=y.dtype)
            mask[0] = 1.0
            mask = mask.view(1, T, 1)
        elif scope == "nonbos":
            mask = torch.ones(T, device=y.device, dtype=y.dtype)
            mask[0] = 0.0
            mask = mask.view(1, T, 1)
        else:
            raise ValueError(scope)
        new_y = y - mask * proj
        if squeezed:
            new_y = new_y.squeeze(0)
        if tup:
            return (new_y,) + rest
        return new_y

    return hook


def main():
    out_json = ROOT.parent / "results" / "e29_svd_ablation.json"
    out_tsv = ROOT.parent / "results" / "e29_svd_ablation.tsv"
    out_json.parent.mkdir(exist_ok=True)

    MODELS = [
        "EleutherAI/pythia-160m",          # distributed trough — control
        "HuggingFaceTB/SmolLM-135M",        # BOS-localized
        "facebook/opt-125m",                # distributed
        "HuggingFaceTB/SmolLM2-135M",       # BOS-localized
    ]

    K_VALUES = [1, 5, 25]
    SCOPES = ["all", "bos", "nonbos"]
    MAX_TOK = 1200

    rows = [
        "model\tlayer\ttrough_frac\tK\tscope\tprose\tcode\tmath\tmulti\tdprose\tdcode\tdmath\tdmulti"
    ]
    all_results = []

    for m in MODELS:
        print(f"\n=== {m} ===", flush=True)
        t_model = time.time()
        try:
            model, tok = load_model(m)
        except Exception as e:
            print(f"  FAILED to load: {e}")
            continue

        # Find trough
        best = find_trough(model, tok)
        if best is None:
            print("  no clear trough — skipping")
            del model
            continue
        name, mod, frac, L, X_trough = best
        print(f"  trough at L{L}: {name} (r²>0.9 = {frac*100:.0f}%)", flush=True)

        # SVD
        V_max, S = compute_svd_directions(X_trough, max(K_VALUES))
        S2 = (S ** 2)
        top_var_frac = [(S2[i] / S2.sum()).item() for i in range(min(5, len(S2)))]
        print(f"  top-5 var fractions: {['%.4f' % v for v in top_var_frac]}", flush=True)

        # Baseline losses
        baseline = {}
        for lbl, txts in DATA.items():
            loss, ntk = measure_loss(model, tok, txts, max_tokens=MAX_TOK)
            baseline[lbl] = loss
        print(f"  baseline: prose={baseline['prose']:.3f} code={baseline['code']:.3f} "
              f"math={baseline['math']:.3f} multi={baseline['multi']:.3f}", flush=True)

        # Sweep K × scope
        for K in K_VALUES:
            V_K = V_max[:, :K]
            for scope in SCOPES:
                h = mod.register_forward_hook(make_ablation_hook(V_K, scope))
                try:
                    abl = {}
                    for lbl, txts in DATA.items():
                        loss, _ = measure_loss(model, tok, txts, max_tokens=MAX_TOK)
                        abl[lbl] = loss
                finally:
                    h.remove()
                d = {lbl: abl[lbl] - baseline[lbl] for lbl in DATA}
                print(f"  K={K:>2d} {scope:>6s}: "
                      f"prose={abl['prose']:.3f}({d['prose']:+.3f}) "
                      f"code={abl['code']:.3f}({d['code']:+.3f}) "
                      f"math={abl['math']:.3f}({d['math']:+.3f}) "
                      f"multi={abl['multi']:.3f}({d['multi']:+.3f})", flush=True)
                rows.append(
                    f"{m}\t{L}\t{frac:.3f}\t{K}\t{scope}\t"
                    f"{abl['prose']:.3f}\t{abl['code']:.3f}\t{abl['math']:.3f}\t{abl['multi']:.3f}\t"
                    f"{d['prose']:.3f}\t{d['code']:.3f}\t{d['math']:.3f}\t{d['multi']:.3f}"
                )
                all_results.append(dict(
                    model=m, layer=L, trough_frac=frac, K=K, scope=scope,
                    baseline=baseline, ablated=abl, delta=d,
                    top_var_frac=top_var_frac,
                ))
        print(f"  model done in {time.time() - t_model:.1f}s", flush=True)
        del model

        # incremental save
        with open(out_tsv, "w") as fh:
            fh.write("\n".join(rows) + "\n")
        with open(out_json, "w") as fh:
            json.dump(all_results, fh, indent=2)

    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
