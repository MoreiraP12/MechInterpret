"""E16: residual-stream rank-vs-depth curves.

If a layer's residual stream is per-channel univariate, the
input-output map of LayerNorm acts as ~768 independent 1-D functions:
the effective rank is high.

If the residual stream is cross-channel mixed (low univariate fraction),
the channels are correlated and the activation tensor has low effective
rank: a few PCA components explain most variance.

For each layer in 4 representative models, compute:
  (a) per-channel univariate r²>0.9 fraction (from E15)
  (b) participation ratio of the singular value spectrum:
        PR = (Σ σ_i)² / Σ σ_i²
      A scale-invariant measure of "effective rank":
        - PR = H if all directions are equal (uniform spectrum)
        - PR = 1 if only one direction has all the energy
  (c) fraction-of-variance in top 5 PCs (cheap cross-check)

Plotting PR vs depth alongside univariate fraction reveals what's
happening at the "trough" — whether non-univariate channels are
heavily cross-mixed (low PR) or just non-axis-aligned (high PR).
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

from e3_layernorm_dyt import per_channel_univariate_R2

DEVICE = torch.device("cpu")

CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely. " * 4,
    "It was the best of times, it was the worst of times. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
    "Mr and Mrs Dursley, of number four, Privet Drive. " * 3,
    "In a hole in the ground there lived a hobbit. " * 4,
]


def load_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(DEVICE).eval()
    return model, tok


def find_norms(model):
    out = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if "LayerNorm" in cls or "RMSNorm" in cls:
            out.append((name, mod, cls))
    return out


def layer_index_from_name(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p in ("h", "layers"):
            if i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    return -1
    return -1


def classify_norm_position(name: str) -> str:
    low = name.lower()
    if low.endswith(".norm") or low.endswith(".ln_f") or low.endswith(".final_layer_norm"):
        return "model_final"
    if "input_layernorm" in low or "ln_1" in low or "self_attn_layer_norm" in low:
        return "pre_attn"
    if "post_attention_layernorm" in low or "ln_2" in low:
        return "pre_mlp"
    if "final_layer_norm" in low and "layers" in low:
        return "pre_mlp"
    return "other"


@torch.no_grad()
def capture_inputs_of_norms(model, tok, norms, token_limit: int = 1500):
    """Capture the INPUT of every norm — equivalent to the residual stream
    at that depth. Output not needed since r² and rank are computed on input.
    Actually we still need output for r² — keep both."""
    captured = {name: {"in": [], "out": []} for name, _, _ in norms}

    handles = []
    for name, mod, _ in norms:
        def make_hook(nm):
            def hook(m, inputs, output):
                if isinstance(inputs, tuple):
                    if len(inputs) == 0:
                        return
                    x_in = inputs[0]
                else:
                    x_in = inputs
                if not torch.is_tensor(x_in):
                    return
                x_in = x_in.detach()
                if isinstance(output, tuple):
                    output = output[0]
                if not torch.is_tensor(output):
                    return
                out = output.detach()
                if x_in.dim() >= 2:
                    x_in = x_in.reshape(-1, x_in.shape[-1])
                if out.dim() >= 2:
                    out = out.reshape(-1, out.shape[-1])
                captured[nm]["in"].append(x_in)
                captured[nm]["out"].append(out)
            return hook
        handles.append(mod.register_forward_hook(make_hook(name)))

    try:
        n = 0
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
            model(ids)
            n += ids.shape[-1]
            if n >= token_limit:
                break
    finally:
        for h in handles:
            h.remove()

    out = {}
    for name in captured:
        if captured[name]["in"]:
            X = torch.cat(captured[name]["in"], dim=0)
            Y = torch.cat(captured[name]["out"], dim=0)
            out[name] = (X, Y)
    return out


def participation_ratio(X: Tensor) -> float:
    """PR of the singular spectrum of X (after centering). Equivalent to
    PR of the covariance eigenvalues.
    PR = (Σ λ_i)² / Σ λ_i² where λ are squared singular values."""
    Xc = X - X.mean(dim=0, keepdim=True)
    # Use SVD on the centered matrix (rows = tokens, cols = channels)
    try:
        s = torch.linalg.svdvals(Xc)
    except Exception:
        return float("nan")
    lam = (s ** 2)
    if lam.sum() < 1e-30:
        return float("nan")
    return float((lam.sum() ** 2 / (lam.pow(2).sum())).item())


def top_k_var_frac(X: Tensor, k: int = 5) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(Xc)
    except Exception:
        return float("nan")
    lam = (s ** 2)
    if lam.sum() < 1e-30:
        return float("nan")
    return float(lam[:k].sum() / lam.sum())


def compute_curve(model_name: str):
    print(f"\n=== {model_name} ===", flush=True)
    try:
        model, tok = load_model(model_name)
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None
    norms = find_norms(model)
    print(f"  loaded: {len(norms)} norms", flush=True)
    t0 = time.time()
    io = capture_inputs_of_norms(model, tok, norms, token_limit=1500)
    cap_t = time.time() - t0

    rows = []
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape[1] < 4 or X.shape[0] < 32:
            continue
        H = X.shape[1]
        # We use Y (the output of the norm) for r² because r²(X[:,c], Y[:,c])
        # is the relevant property; but the input X is what determines rank.
        r2 = per_channel_univariate_R2(X, Y) if X.shape == Y.shape else None
        rows.append(dict(
            module=name,
            module_kind=cls,
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=H,
            n_tokens=int(X.shape[0]),
            frac_r2_0_9=float((r2 > 0.9).float().mean().item()) if r2 is not None else None,
            participation_ratio=participation_ratio(X),
            participation_ratio_normalized=participation_ratio(X) / H,
            top5_var_frac=top_k_var_frac(X, k=5),
        ))
    print(f"  scanned in {cap_t:.1f}s", flush=True)
    del model
    return dict(model=model_name, rows=rows)


def main():
    out_tsv = ROOT.parent / "results" / "e16_rank_curves.tsv"
    out_json = ROOT.parent / "results" / "e16_rank_curves.json"
    out_tsv.parent.mkdir(exist_ok=True)

    # 4 representative models spanning the U-shape patterns
    MODELS = [
        "gpt2",                          # flat-high
        "facebook/opt-125m",             # monotone-up
        "EleutherAI/pythia-160m",        # failed recovery
        "EleutherAI/pythia-410m",        # full recovery
        "HuggingFaceTB/SmolLM-135M",     # plateau-then-cliff
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # late transition
    ]

    rows = ["model\tmodule\tposition\tlayer\tH\tfrac_r²>0.9\tPR\tPR/H\ttop5_var_frac"]
    all_results = []
    for m in MODELS:
        try:
            r = compute_curve(m)
        except Exception as e:
            print(f"  {m}: crashed ({e})", flush=True)
            continue
        if r is None:
            continue
        all_results.append(r)
        for sub in r["rows"]:
            rows.append(
                f"{m}\t{sub['module']}\t{sub['position']}\t{sub['layer']}\t{sub['H']}\t"
                f"{sub['frac_r2_0_9']:.3f}\t{sub['participation_ratio']:.2f}\t"
                f"{sub['participation_ratio_normalized']:.3f}\t{sub['top5_var_frac']:.3f}"
            )

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
